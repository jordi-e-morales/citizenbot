import os
from typing import List, Dict, Optional

from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter, FieldCondition, MatchValue
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import OllamaEmbeddings
from .config import get_config

EMB_NAME = os.getenv("EMB_MODEL", "nomic-embed-text")
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
COLL = os.getenv("QDRANT_COLLECTION", "cdmx_docs")
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "http://host.docker.internal:11434/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "not-needed")


class QdrantRetriever:
    def __init__(self, collection: str = COLL, url: str = QDRANT_URL, emb_model: Optional[str] = None):
        self.client = QdrantClient(url=url)
        self.collection = collection
        # Flexible embeddings via runtime config: openai or ollama (auto-detect by URL if provider==auto)
        cfg = get_config()
        model = emb_model or cfg.get("emb_model", EMB_NAME)
        base = (cfg.get("emb_api_base", OPENAI_API_BASE) or OPENAI_API_BASE).rstrip("/")
        provider = (cfg.get("emb_provider", "auto") or "auto").lower()
        if provider == "openai" or (provider == "auto" and base.endswith("/v1")):
            # OpenAI-compatible
            key = cfg.get("openai_api_key", OPENAI_API_KEY)
            self.emb = OpenAIEmbeddings(model=model, base_url=base, api_key=key)
        else:
            # Ollama native (strip trailing /v1 if present)
            if base.endswith("/v1"):
                base = base[:-3]
            self.emb = OllamaEmbeddings(model=model, base_url=base)

    def _build_filter(
        self,
        domain: Optional[str] = None,
        doc_type: Optional[str] = None,
        doc_id: Optional[str] = None,
        filename: Optional[str] = None,
    ):
        must = []
        if domain:
            must.append(FieldCondition(key="domain", match=MatchValue(value=domain)))
        if doc_type:
            must.append(FieldCondition(key="doc_type", match=MatchValue(value=doc_type)))
        if doc_id:
            must.append(FieldCondition(key="doc_id", match=MatchValue(value=doc_id)))
        if filename:
            must.append(FieldCondition(key="filename", match=MatchValue(value=filename)))
        return Filter(must=must) if must else None

    def search(
        self,
        query: str,
        k: int = 5,
        domain: Optional[str] = None,
        doc_type: Optional[str] = None,
        doc_id: Optional[str] = None,
        filename: Optional[str] = None,
    ) -> List[Dict]:
        vec = self.emb.embed_query(query)
        flt = self._build_filter(domain=domain, doc_type=doc_type, doc_id=doc_id, filename=filename)
        hits = self.client.search(collection_name=self.collection, query_vector=vec, limit=k, with_payload=True, query_filter=flt)
        results = []
        for h in hits:
            p = h.payload or {}
            p["_score"] = h.score
            results.append(p)
        return results

    @staticmethod
    def format_context(results: List[Dict]) -> str:
        parts = []
        for i, p in enumerate(results, 1):
            where = p.get("heading") or p.get("page") or "sección"
            parts.append(
                f"[{i}] {p.get('text','')[:1200]}\n({p.get('title')}, {where}, {p.get('snapshot_date')})"
            )
        return "\n\n".join(parts)
