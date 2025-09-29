import os
from threading import RLock
from typing import Dict

# Thread-safe in-memory runtime configuration for LLM settings
_lock = RLock()
_config: Dict[str, str] = {
    "openai_api_base": os.getenv("OPENAI_API_BASE", "http://198.19.5.70:8501/v1"),
    "llm_model": os.getenv("LLM_MODEL", "llama-3.1-8b-instruct"),
    "openai_api_key": os.getenv("OPENAI_API_KEY", "not-needed"),
    # Embeddings runtime config (defaults to same base if EMB_API_BASE not set)
    "emb_api_base": os.getenv("EMB_API_BASE", os.getenv("OPENAI_API_BASE", "http://198.19.5.70:8501/v1")),
    "emb_model": os.getenv("EMB_MODEL", "nomic-embed-text"),
    "emb_provider": os.getenv("EMB_PROVIDER", "auto"),  # one of: auto, openai, ollama
}


def get_config() -> Dict[str, str]:
    with _lock:
        # return a copy to avoid external mutation
        return dict(_config)


def update_config(*, openai_api_base: str | None = None, llm_model: str | None = None, openai_api_key: str | None = None, emb_api_base: str | None = None, emb_model: str | None = None, emb_provider: str | None = None) -> Dict[str, str]:
    with _lock:
        if openai_api_base is not None:
            _config["openai_api_base"] = openai_api_base
        if llm_model is not None:
            _config["llm_model"] = llm_model
        if openai_api_key is not None:
            _config["openai_api_key"] = openai_api_key
        if emb_api_base is not None:
            _config["emb_api_base"] = emb_api_base
        if emb_model is not None:
            _config["emb_model"] = emb_model
        if emb_provider is not None:
            _config["emb_provider"] = emb_provider
        return dict(_config)
