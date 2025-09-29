import os
from typing import Dict, List, Optional

from langchain_core.output_parsers import StrOutputParser
from tavily import TavilyClient
from langchain_openai import ChatOpenAI
from .config import get_config

from .retriever import QdrantRetriever
from .prompts import RAG_PROMPT, DISCLAIMER
from .cache import get as cache_get, set as cache_set, make_key

# Configuración
EMB_NAME = os.getenv("EMB_MODEL", "nomic-embed-text")
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
COLL = os.getenv("QDRANT_COLLECTION", "cdmx_docs")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.1-8b-instruct")
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "http://198.19.5.70:8501/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "not-needed")

ALLOWLIST = os.getenv(
    "TAVILY_ALLOW",
    "gob.mx,cdmx.gob.mx,aire.cdmx.gob.mx,sedema.cdmx.gob.mx",
).split(",")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

# --- Helpers ---

def _format_history(history: Optional[List[List[str]]], max_turns: int = 4) -> str:
    if not history:
        return "(sin historial)"
    # Take the last max_turns turns
    recent = history[-max_turns:]
    lines: List[str] = []
    for pair in recent:
        # Each pair is [user, assistant]
        try:
            user_msg = pair[0] if len(pair) > 0 else ""
            asst_msg = pair[1] if len(pair) > 1 else ""
        except Exception:
            user_msg, asst_msg = "", ""
        if user_msg:
            lines.append(f"Usuario: {user_msg}")
        if asst_msg:
            lines.append(f"Asistente: {asst_msg}")
    return "\n".join(lines) if lines else "(sin historial)"


# --- RAG_QA ---

def tool_rag_qa(query: str, history: Optional[List[List[str]]] = None) -> Dict:
    retr = QdrantRetriever(collection=COLL, url=QDRANT_URL)
    results = retr.search(query, k=5)
    context = retr.format_context(results)
    hist_txt = _format_history(history)

    cfg = get_config()
    llm = ChatOpenAI(
        model=cfg.get("llm_model", LLM_MODEL),
        base_url=cfg.get("openai_api_base", OPENAI_API_BASE),
        api_key=cfg.get("openai_api_key", OPENAI_API_KEY),
        temperature=0.1,
    )
    chain = RAG_PROMPT | llm | StrOutputParser()
    answer = chain.invoke({"query": query, "context": context, "history": hist_txt})

    # Build simple citation strings: prefer document title, else filename
    citations = []
    seen = set()
    for r in results:
        title = (r.get("title") or "").strip()
        src = r.get("source_url") or ""
        filename = os.path.basename(src.replace("file://", "")) if src else ""
        name = title if title else (filename or "(sin título)")
        if name not in seen:
            citations.append(name)
            seen.add(name)
    if DISCLAIMER not in answer:
        answer = f"{answer}\n\n{DISCLAIMER}"

    return {"text": answer, "citations": citations, "tool": "RAG_QA"}


# --- WEB_FETCH (Tavily con allowlist + caché) ---

def tool_web_fetch(query: str, include_domains: List[str] | None = None) -> Dict:
    doms = tuple(include_domains or ALLOWLIST)
    cache_key = make_key("tavily", query, doms)
    cached = cache_get(cache_key)
    if cached:
        return cached | {"tool": "WEB_FETCH", "cached": True}

    if not TAVILY_API_KEY:
        return {
            "text": "No hay API key de Tavily configurada. Operando en modo offline.",
            "hits": [],
            "citations": [],
            "tool": "WEB_FETCH",
            "cached": False,
        }

    tv = TavilyClient(api_key=TAVILY_API_KEY)
    res = tv.search(query=query, include_domains=list(doms), max_results=5)
    hits = [
        {"title": r["title"], "url": r["url"], "snippet": r.get("content", "")}
        for r in res.get("results", [])
    ]
    # Build markdown link citations
    md_cites = []
    for h in hits:
        title = (h.get("title") or h.get("url") or "(sin título)")
        url = h.get("url") or ""
        md_cites.append(f"[{title}]({url})" if url else title)
    out = {
        "hits": hits,
        "text": hits[0]["snippet"] if hits else "",
        "citations": md_cites,
        "tool": "WEB_FETCH",
        "cached": False,
    }
    cache_set(cache_key, out)
    return out


# --- HYBRID_QA (RAG + WEB combinados) ---

def _build_web_context(hits: List[Dict], max_chars: int = 900) -> str:
    parts = []
    for i, h in enumerate(hits, 1):
        title = (h.get("title") or h.get("url") or "(sin título)").strip()
        snip = (h.get("snippet") or "").strip()
        if len(snip) > max_chars:
            snip = snip[: max_chars - 3] + "..."
        parts.append(f"[W{i}] {snip}\n({title})")
    return "\n\n".join(parts)


def tool_hybrid_qa(query: str, history: Optional[List[List[str]]] = None) -> Dict:
    # Local RAG
    retr = QdrantRetriever(collection=COLL, url=QDRANT_URL)
    results = retr.search(query, k=5)
    ctx_local = retr.format_context(results)
    hist_txt = _format_history(history)

    # Web fetch (leverages caching)
    web = tool_web_fetch(query)
    hits = web.get("hits", [])
    ctx_web = _build_web_context(hits)

    # Compose combined context
    combined_context = "".join([
        "LOCAL:\n", (ctx_local or "(sin resultados locales)"),
        "\n\nWEB:\n", (ctx_web or "(sin resultados web)"),
    ])

    # LLM
    cfg = get_config()
    llm = ChatOpenAI(
        model=cfg.get("llm_model", LLM_MODEL),
        base_url=cfg.get("openai_api_base", OPENAI_API_BASE),
        api_key=cfg.get("openai_api_key", OPENAI_API_KEY),
        temperature=0.1,
    )
    chain = RAG_PROMPT | llm | StrOutputParser()
    answer = chain.invoke({"query": query, "context": combined_context, "history": hist_txt})

    # Citations: RAG (title/filename) + WEB (title or url)
    cites: List[str] = []
    seen = set()
    # RAG cites
    for r in results:
        title = (r.get("title") or "").strip()
        src = r.get("source_url") or ""
        filename = os.path.basename(src.replace("file://", "")) if src else ""
        name = title if title else (filename or "(sin título)")
        if name and name not in seen:
            cites.append(name)
            seen.add(name)
    # WEB cites
    for h in hits:
        title = (h.get("title") or h.get("url") or "").strip()
        url = (h.get("url") or "").strip()
        nm = f"[{title}]({url})" if url else title
        if nm and nm not in seen:
            cites.append(nm)
            seen.add(nm)

    if DISCLAIMER not in answer:
        answer = f"{answer}\n\n{DISCLAIMER}"

    return {"text": answer, "citations": cites, "tool": "HYBRID_QA"}

# --- RULES_HNC (reglas determinísticas) ---
import json

RULES_PATH = os.path.join(os.path.dirname(__file__), "rules", "hoy_no_circula_2025.json")
try:
    with open(RULES_PATH, "r", encoding="utf-8") as f:
        RULES = json.load(f)
except Exception:
    RULES = {"meta": {"version": "stub"}, "rules_base": {}}


def tool_rules_hnc(terminacion: str, holograma: str, fecha: str, fase: str = "sin_fase") -> Dict:
    # Esta implementación es simplificada para demo.
    # Reglas reales son más complejas; aquí se aplica un placeholder basado en terminación y holograma.
    weekday = _weekday(fecha)
    allowed = True
    motivo = ""

    if holograma in {"1", "2"} and weekday in {1, 2, 3, 4, 5}:  # lunes-viernes
        # prohibido 1 día por semana según terminación par/impar (demo)
        if (weekday % 2 == 0 and int(terminacion) % 2 == 0) or (
            weekday % 2 == 1 and int(terminacion) % 2 == 1
        ):
            allowed = False
            motivo = (
                "Restricción base HNC (demo): día hábil asignado por paridad de terminación para holograma 1/2."
            )

    if fase != "sin_fase":
        # bajo contingencia, restricción adicional (demo)
        if holograma in {"1", "2"}:
            allowed = False
            motivo += " Aplican restricciones por contingencia."

    text = (
        f"Puede circular: {'Sí' if allowed else 'No'} (terminación {terminacion}, holograma {holograma}, {fecha})."
        + (f" Motivo: {motivo}" if motivo else "")
    )
    citations = RULES.get("refs", [
        "https://www.sedema.cdmx.gob.mx/programas/programa/hoy-no-circula",
        "https://www.gob.mx/sedema",
    ])
    return {"text": text, "citations": citations, "tool": "RULES_HNC"}


def _weekday(fecha: str) -> int:
    # 1..7 lunes..domingo
    from datetime import datetime

    dt = datetime.fromisoformat(fecha)
    # Python weekday: 0 lunes .. 6 domingo
    return dt.weekday() + 1
