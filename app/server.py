import time
import logging
from typing import List, Dict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .graph import app as graph_app
from .models import AskReq, AskResp, AdminStats, ConfigUpdate, ConfigOut
from .config import get_config, update_config

logger = logging.getLogger("api")
logging.basicConfig(level=logging.INFO)

api = FastAPI(title="Chatbot Ciudadano CDMX API")
api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

METRICS: Dict[str, List[float] | int] = {
    "latencies_ms": [],
    "cache_hits": 0,
    "cache_misses": 0,
    "total_requests": 0,
}


def _p95(values: List[float]):
    if not values:
        return None
    s = sorted(values)
    k = int(0.95 * (len(s) - 1))
    return s[k]


@api.get("/health")
def health():
    return {"ok": True}


@api.get("/admin/stats", response_model=AdminStats)
def stats():
    return AdminStats(
        total_requests=int(METRICS["total_requests"]),
        p95_latency_ms=_p95(METRICS["latencies_ms"]) if METRICS["latencies_ms"] else None,
        cache_hits=int(METRICS["cache_hits"]),
        cache_misses=int(METRICS["cache_misses"]),
    )


@api.get("/admin/config", response_model=ConfigOut)
def get_runtime_config():
    cfg = get_config()
    return ConfigOut(
        openai_api_base=cfg.get("openai_api_base", ""),
        llm_model=cfg.get("llm_model", ""),
        openai_api_key_set=bool(cfg.get("openai_api_key")),
        emb_api_base=cfg.get("emb_api_base", cfg.get("openai_api_base", "")),
        emb_model=cfg.get("emb_model", ""),
        emb_provider=cfg.get("emb_provider", "auto"),
    )


@api.post("/admin/config", response_model=ConfigOut)
def set_runtime_config(req: ConfigUpdate):
    cfg = update_config(
        openai_api_base=req.openai_api_base,
        llm_model=req.llm_model,
        openai_api_key=req.openai_api_key,
        emb_api_base=req.emb_api_base,
        emb_model=req.emb_model,
        emb_provider=req.emb_provider,
    )
    return ConfigOut(
        openai_api_base=cfg.get("openai_api_base", ""),
        llm_model=cfg.get("llm_model", ""),
        openai_api_key_set=bool(cfg.get("openai_api_key")),
        emb_api_base=cfg.get("emb_api_base", cfg.get("openai_api_base", "")),
        emb_model=cfg.get("emb_model", ""),
        emb_provider=cfg.get("emb_provider", "auto"),
    )


@api.post("/ask", response_model=AskResp)
def ask(req: AskReq):
    t0 = time.time()
    state = {
        "question": req.question,
        "intent": "",
        "answer": "",
        "citations": [],
        "meta": {},
        "include_web": bool(getattr(req, "include_web", False)),
        "history": getattr(req, "history", None) or [],
    }
    out = graph_app.invoke(state)
    dt_ms = (time.time() - t0) * 1000

    METRICS["total_requests"] = int(METRICS["total_requests"]) + 1
    METRICS["latencies_ms"].append(dt_ms)
    if out.get("meta", {}).get("cached"):
        METRICS["cache_hits"] = int(METRICS["cache_hits"]) + 1
    else:
        METRICS["cache_misses"] = int(METRICS["cache_misses"]) + 1

    logger.info({
        "event": "ask",
        "intent": out.get("intent"),
        "tool": out.get("meta", {}).get("tool_used"),
        "cached": out.get("meta", {}).get("cached", False),
        "latency_ms": round(dt_ms, 2),
    })

    return AskResp(**out)
