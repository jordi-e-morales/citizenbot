# Chatbot Ciudadano CDMX (on‑prem)

Asistente cívico con RAG, UI web y API, diseñado para correr on‑premise.

Características:
- LLM por API OpenAI‑compatible (p. ej. vLLM) o Ollama
- RAG con Qdrant + embeddings configurables (Ollama nativo u OpenAI‑compatible)
- Orquestación con LangGraph (herramientas: RAG, Web, Reglas HNC)
- Búsqueda web con Tavily (allowlist + caché SQLite)
- API: FastAPI
- UI: Gradio
- Despliegue: Docker Compose

## Estructura
```
.
├─ app/
│  ├─ server.py          # FastAPI (endpoints /ask, /admin/*)
│  ├─ ui.py              # Gradio UI
│  ├─ graph.py           # LangGraph: intents y enrutamiento a herramientas
│  ├─ tools.py           # RAG, HYBRID (RAG+Web), Reglas HNC
│  ├─ retriever.py       # Qdrant + embeddings
│  ├─ ingest.py          # Ingesta de snapshots a Qdrant
│  ├─ prompts.py         # Prompt RAG (incluye {history} efímero)
│  ├─ models.py          # Esquemas Pydantic (AskReq/Resp, Config*)
│  ├─ config.py          # Config en memoria (runtime) con emb_provider
│  └─ rules/             # Reglas simplificadas HNC (demo)
├─ data/snapshots/       # Coloca aquí PDF/HTML/CSV a indexar
├─ docker/
│  ├─ Dockerfile.api
│  └─ Dockerfile.ui
├─ docker-compose.yml    # Servicios: qdrant, api, ui
├─ .env.example          # Variables de entorno de ejemplo
└─ README.md
```

## Requisitos
- Docker y Docker Compose
- Acceso a un servidor de LLM y uno de embeddings (pueden ser el mismo)

## Configuración (.env)
1) Copia `.env.example` a `.env` y ajusta:

- LLM (chat)
  - `OPENAI_API_BASE` (OpenAI‑compatible), p. ej. `http://host:8000/v1` o `http://ollama:11434/v1`
  - `LLM_MODEL` (p. ej. `llama-3.1-8b-instruct`)

- Embeddings (consulta y/o ingesta)
  - Opción A: OpenAI‑compatible
    - `EMB_PROVIDER=openai`
    - `EMB_API_BASE=http://<host>:<port>/v1` (nota: con `/v1`)
    - `EMB_MODEL=<modelo>` (p. ej. `text-embedding-3-large`, `bge-small-en-v1.5`)
  - Opción B: Ollama nativo
    - `EMB_PROVIDER=ollama`
    - `EMB_API_BASE=http://<host>:11434` (nota: sin `/v1`)
    - `EMB_MODEL=nomic-embed-text`

- Qdrant
  - `QDRANT_URL=http://qdrant:6333`
  - `QDRANT_COLLECTION=<nombre>` (recomendado: usa un nombre por modelo para evitar mismatch de dimensión)

- Tavily (opcional)
  - `TAVILY_API_KEY=<clave>` y `TAVILY_ALLOW=<dominios>`

2) Coloca tus archivos en `data/snapshots/` (PDF/HTML/CSV).

## Levantar servicios
```bash
docker compose up -d --build qdrant api ui
```

## Ingesta a Qdrant
```bash
docker compose run --rm api python -m app.ingest
```

## Uso
- UI: http://localhost:${UI_HOST_PORT:-7031}
- API salud: http://localhost:${API_HOST_PORT:-7030}/health
- Preguntar (POST /ask):
```bash
curl -X POST http://localhost:${API_HOST_PORT:-7030}/ask -H 'Content-Type: application/json' -d '{"question":"¿Requisitos verificación?"}'
```
- Stats: http://localhost:${API_HOST_PORT:-7030}/admin/stats
- Config en runtime (GET/POST): http://localhost:${API_HOST_PORT:-7030}/admin/config
  - Campos soportados: `openai_api_base`, `llm_model`, `openai_api_key`, `emb_api_base`, `emb_model`, `emb_provider`

## Memoria de conversación (efímera)
- La UI envía el `history` de los últimos turnos y el prompt (`app/prompts.py`) lo incluye como contexto para resolver ambigüedades.
- No se almacena de forma persistente.

## Solución de problemas
- 400 `invalid input type` al ingerir o consultar
  - Estás llamando `/v1/embeddings` a un servidor que no implementa embeddings (p. ej., Ollama OpenAI‑compat). Usa `EMB_PROVIDER=ollama` y `EMB_API_BASE` sin `/v1`.
- `Connection refused`
  - El contenedor `api` no alcanza el host/puerto. En Compose, prefiere endpoints internos (`http://ollama:11434`, `http://qdrant:6333`).
- `Dimension mismatch` en Qdrant
  - Cambia `QDRANT_COLLECTION` al cambiar de modelo de embeddings y re‑ingiere.
- Pruebas rápidas desde el contenedor `api`:
```bash
docker compose exec api python -c "import requests;print(requests.get('http://qdrant:6333',timeout=5).status_code)"
# OpenAI‑compatible embeddings
docker compose exec api python -c "import requests;print(requests.post('http://host.docker.internal:8000/v1/embeddings',json={'model':'<model>','input':'hola'},timeout=10).status_code)"
# Ollama nativo embeddings
docker compose exec api python -c "import requests;print(requests.post('http://host.docker.internal:11434/api/embeddings',json={'model':'nomic-embed-text','prompt':'hola'},timeout=10).status_code)"
```

## Despliegue en otro servidor
1. Clona el repo y prepara `.env` según tu entorno.
2. (Opcional) Añade un servicio `ollama` al `docker-compose.yml` para no depender de `host.docker.internal` y usa `EMB_API_BASE=http://ollama:11434`.
3. Inicia: `docker compose up -d --build qdrant api ui`.
4. Ingresa datos: `docker compose run --rm api python -m app.ingest`.
5. Abre la UI y prueba.

```

## Licencia y aviso
- Uso demostrativo; valida siempre contra fuentes oficiales.
