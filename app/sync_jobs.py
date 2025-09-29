import os
import time
import logging

from .tools import tool_web_fetch

INTERVAL = int(os.getenv("SYNC_INTERVAL_SECONDS", "600"))

QUERIES = [
    "CAMe contingencia ambiental hoy CDMX",
    "IMECA hoy CDMX",
]


def main():
    logging.basicConfig(level=logging.INFO)
    logging.info("[worker] Iniciando prewarm de caché web…")
    while True:
        for q in QUERIES:
            res = tool_web_fetch(q)
            logging.info(
                {
                    "event": "prewarm",
                    "query": q,
                    "hits": len(res.get("hits", [])),
                    "cached": res.get("cached", False),
                }
            )
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
