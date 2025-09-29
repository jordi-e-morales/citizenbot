import os
import json
import sqlite3
import time
from typing import Optional, Tuple

CACHE_DB = os.getenv("CACHE_DB", "/workspace/web_cache.sqlite3")
DEFAULT_TTL = int(os.getenv("WEB_CACHE_TTL_SECONDS", "3600"))


def _ensure_db():
    os.makedirs(os.path.dirname(CACHE_DB), exist_ok=True)
    conn = sqlite3.connect(CACHE_DB)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS web_cache (
            key TEXT PRIMARY KEY,
            created_at INTEGER NOT NULL,
            ttl_seconds INTEGER NOT NULL,
            value TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def make_key(prefix: str, query: str, allowlist: Tuple[str, ...]) -> str:
    normalized = f"{prefix}::{query}::{'|'.join(sorted(allowlist))}"
    return str(abs(hash(normalized)))


def get(key: str) -> Optional[dict]:
    _ensure_db()
    now = int(time.time())
    conn = sqlite3.connect(CACHE_DB)
    cur = conn.cursor()
    cur.execute("SELECT created_at, ttl_seconds, value FROM web_cache WHERE key=?", (key,))
    row = cur.fetchone()
    conn.close()
    if not row:
        return None
    created_at, ttl, value = row
    if now - created_at > ttl:
        return None
    try:
        return json.loads(value)
    except Exception:
        return None


def set(key: str, value: dict, ttl_seconds: int = DEFAULT_TTL) -> None:
    _ensure_db()
    now = int(time.time())
    payload = json.dumps(value, ensure_ascii=False)
    conn = sqlite3.connect(CACHE_DB)
    cur = conn.cursor()
    cur.execute(
        "REPLACE INTO web_cache(key, created_at, ttl_seconds, value) VALUES(?,?,?,?)",
        (key, now, ttl_seconds, payload),
    )
    conn.commit()
    conn.close()
