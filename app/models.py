from typing import List, Dict, Optional
from pydantic import BaseModel, Field


class AskReq(BaseModel):
    question: str = Field(..., description="Pregunta del ciudadano")
    include_web: Optional[bool] = Field(False, description="Combinar RAG con búsqueda web")
    history: Optional[List[List[str]]] = Field(None, description="Historial de la conversación como lista de [usuario, asistente]")


class AskResp(BaseModel):
    question: str
    intent: str
    answer: str
    citations: List
    meta: Dict


class AdminStats(BaseModel):
    total_requests: int
    p95_latency_ms: Optional[float]
    cache_hits: int
    cache_misses: int


class ConfigUpdate(BaseModel):
    openai_api_base: Optional[str] = None
    llm_model: Optional[str] = None
    openai_api_key: Optional[str] = None
    emb_api_base: Optional[str] = None
    emb_model: Optional[str] = None
    emb_provider: Optional[str] = None  # one of: auto, openai, ollama


class ConfigOut(BaseModel):
    openai_api_base: str
    llm_model: str
    openai_api_key_set: bool
    emb_api_base: str
    emb_model: str
    emb_provider: str
