import os
import glob
import datetime
import uuid
from pathlib import Path
from typing import List, Dict

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct

# Loaders y splitters de LangChain
from langchain_community.document_loaders import PyPDFLoader, CSVLoader
try:
    from langchain_community.document_loaders import UnstructuredHTMLLoader  # puede requerir dependencias del sistema
    HAS_UNSTRUCTURED = True
except Exception:
    HAS_UNSTRUCTURED = False
    from langchain_community.document_loaders import BSHTMLLoader as FallbackHTMLLoader
  
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings

EMB_NAME = os.getenv("EMB_MODEL", "nomic-embed-text")
COLL = os.getenv("QDRANT_COLLECTION", "cdmx_docs")
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
SNAP_DIR = Path(os.getenv("SNAP_DIR", "data/snapshots")).resolve()
# Prefer EMB_API_BASE if present, else fall back to OPENAI_API_BASE, finally to default host
_emb_base = os.getenv("EMB_API_BASE", os.getenv("OPENAI_API_BASE", "http://host.docker.internal:11434"))
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "not-needed")
EMB_PROVIDER = os.getenv("EMB_PROVIDER", "auto").lower()
OLLAMA_BASE = _emb_base


def load_docs_from_snapshots() -> List[Dict]:
    docs: List[Dict] = []
    if not SNAP_DIR.exists():
        print(f"[ingest] SNAP_DIR no existe: {SNAP_DIR}")
        return docs

    paths = list(SNAP_DIR.rglob("*"))
    print(f"[ingest] Explorando {len(paths)} archivos en {SNAP_DIR}")

    for path in paths:
        if not path.is_file():
            continue
        try:
            if path.suffix.lower() == ".pdf":
                loader = PyPDFLoader(str(path))
                loaded = loader.load()
            elif path.suffix.lower() in [".html", ".htm"]:
                if HAS_UNSTRUCTURED:
                    loader = UnstructuredHTMLLoader(str(path))
                else:
                    loader = FallbackHTMLLoader(str(path))
                loaded = loader.load()
            elif path.suffix.lower() in [".csv"]:
                loader = CSVLoader(str(path))
                loaded = loader.load()
            else:
                continue
        except Exception as e:
            print(f"[ingest] Error cargando {path}: {e}")
            continue

        for d in loaded:
            md = d.metadata or {}
            md.setdefault("title", path.stem)
            md.setdefault("snapshot_date", datetime.date.today().isoformat())
            md.setdefault("source_url", f"file://{path}")
            md.setdefault("domain", "local")
            md.setdefault("doc_type", path.suffix.lower().lstrip("."))
            md.setdefault("filename", path.name)
            md.setdefault("doc_id", str(uuid.uuid5(uuid.NAMESPACE_URL, f"file://{path}")))
            docs.append({"text": d.page_content, "meta": md})
    return docs


essplitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)

def chunk_docs(raw_docs: List[Dict]) -> List[Dict]:
    chunks: List[Dict] = []
    for d in raw_docs:
        for idx, c in enumerate(essplitter.split_text(d["text"])):
            meta = d["meta"].copy()
            meta.setdefault("_chunk_index", idx)
            chunks.append({"text": c, "meta": meta})
    return chunks


def ensure_collection(client: QdrantClient, dim: int):
    collections = [c.name for c in client.get_collections().collections]
    if COLL not in collections:
        client.create_collection(
            collection_name=COLL,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        print(f"[ingest] Colección creada: {COLL} (dim={dim})")
    else:
        print(f"[ingest] Colección existente: {COLL}")


def main():
    print("[ingest] Iniciando ingesta…")
    base = (_emb_base or "").rstrip("/")
    # Choose provider: explicit provider, else auto by URL suffix
    if EMB_PROVIDER == "openai" or (EMB_PROVIDER == "auto" and base.endswith("/v1")):
        # OpenAI-compatible embeddings endpoint
        emb = OpenAIEmbeddings(model=EMB_NAME, base_url=base, api_key=OPENAI_API_KEY)
    else:
        # Ollama native (strip trailing /v1 if present)
        if base.endswith("/v1"):
            base = base[:-3]
        emb = OllamaEmbeddings(model=EMB_NAME, base_url=base)
    client = QdrantClient(url=QDRANT_URL)

    # dimensión de embeddings
    # cálculo empírico sobre Ollama embeddings
    dim = len(emb.embed_query("hola"))
    ensure_collection(client, dim)

    raw_docs = load_docs_from_snapshots()
    if not raw_docs:
        print("[ingest] No se encontraron documentos para indexar.")
        return

    docs = chunk_docs(raw_docs)
    print(f"[ingest] Chunks generados: {len(docs)}")

    vectors = emb.embed_documents([d["text"] for d in docs])
    points = [
        PointStruct(
            id=str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{docs[i]['meta'].get('source_url','')}|{i}",
                )
            ),
            vector=v,
            payload=docs[i]["meta"] | {"text": docs[i]["text"]},
        )
        for i, v in enumerate(vectors)
    ]
    client.upsert(collection_name=COLL, points=points)
    print(f"[ingest] Indexed {len(points)} chunks into {COLL}")


if __name__ == "__main__":
    main()
