# Agentic MCP RAG-SQL Router

An enterprise **E-Commerce Operations** AI copilot combining **hybrid document search** (Qdrant dense + BM25 sparse vectors with RRF fusion) and **strictly read-only PostgreSQL analytics** over standalone **Model Context Protocol (MCP)** Streamable HTTP servers, orchestrated by a **LangGraph** router & plan-and-execute agent, streamed via **FastAPI SSE** to a **Next.js** UI.

---

## Architecture

```mermaid
flowchart LR
    UI["Next.js Frontend<br/>(frontend/)"] -->|"POST /api/chat (server proxy<br/>adds X-API-Key)"| API["FastAPI + SSE<br/>(backend/api/)"]
    API --> Cache["Redis<br/>(cache + rate limit + upload status)"]
    API --> Agent["LangGraph Agent<br/>(router -> fast paths or<br/>planner -> executor <-> reflector -> synthesizer)"]
    Agent -->|"Streamable HTTP /mcp"| RAG["RAG MCP Server :8001<br/>(search_documents, list_indexed_documents)"]
    Agent -->|"Streamable HTTP /mcp"| SQL["SQL MCP Server :8002<br/>(get_database_schema, run_read_only_query)"]
    RAG --> Qdrant[("Qdrant<br/>dense + BM25 RRF")]
    SQL --> Guard["sqlglot AST Guardrails"] --> PG[("PostgreSQL 16<br/>role: readonly_agent")]
    API -.->|"optional"| LF["Langfuse v5"]
```

## Repository Layout

The root directory contains **3 top-level folders**: `backend/`, `frontend/`, and `docs/`.

- **`backend/`**: FastAPI API (`api/`), LangGraph agent (`agent/`), Redis client (`cache/`), config/LLM/tracing (`core/`), Postgres schema & seed (`db/`), PDF ingestion & Qdrant indexer (`ingestion/`), MCP servers & AST SQL guardrails (`mcp_servers/`), CLI utilities (`scripts/`), evaluation harness (`evals/`), and tests (`tests/`).
- **`frontend/`**: Next.js App Router + Tailwind + TypeScript strict UI (`UploadSidebar`, `ChatPanel`, collapsible `TracePanel`, server-side API key proxies, and Vitest SSE parser tests).
- **`docs/`**: [PROGRESS_GUIDE.md](./docs/PROGRESS_GUIDE.md), [DECISIONS.md](./docs/DECISIONS.md), [DEPLOY.md](./docs/DEPLOY.md), [AGENT_BUILD_SPEC.md](./docs/AGENT_BUILD_SPEC.md), [app_disc.md](./docs/app_disc.md), and sample policy PDFs (`docs/sample_pdfs/`).

---

## Quickstart

### 1. Offline / Fake Mode (No API keys or Docker required)

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1   |   macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"

FAKE_MODELS=1 APP_API_KEY=dev-key ruff check .
FAKE_MODELS=1 APP_API_KEY=dev-key pytest -m "not integration" -q
```

Frontend checks:

```bash
cd frontend
npm install
npm test && npm run typecheck && npm run lint && npm run build
```

### 2. Full Local Stack (Docker + Live Gemini API Key)

1. Copy `.env.example` to `.env` and fill in `GEMINI_API_KEY`, `GEMINI_CHAT_MODEL`, `GEMINI_EMBED_MODEL`, `EMBED_DIM`, and `APP_API_KEY`.
2. Start Postgres, Redis, Qdrant, both MCP servers, and FastAPI:
   ```bash
   docker compose --profile local up -d --build
   ```
3. Seed PostgreSQL and generate + index the sample policy PDFs:
   ```bash
   python -m backend.db.seed
   python -m backend.scripts.make_sample_pdfs
   python -m backend.ingestion.indexer docs/sample_pdfs/
   ```
4. Verify MCP servers and start the Next.js UI:
   ```bash
   python -m backend.scripts.mcp_smoke --only all
   cd frontend && BACKEND_URL=http://localhost:8000 APP_API_KEY=<your-key> npm run dev
   ```

---

## API & SSE Reference

- `GET /api/health` (no auth) — Checks Postgres, Redis, and Qdrant (`200 ok` / `503 degraded`).
- `POST /api/chat/stream` (`X-API-Key` required) — Body `{"query": "...", "session_id": "..."}`. Streams SSE events in order:
  - `trace` (`cache`, `route`, `step_start`, `retrieval`, `sql`, `step_result`, `replan`, `limit_reached`)
  - `plan` (`{"steps": [...]}`)
  - `citation` (`{"citations": [{"doc_name", "page", "score", "snippet"}]}`)
  - `token` (`{"text": "..."}` — emitted only from `synthesizer_node`)
  - `done` (`{"latency_ms", "trace_id", "cache_hit", "session_id"}`)
  - `error` (`{"message": "..."}`)
- `POST /api/documents/upload` (`X-API-Key` required) — Multipart PDF upload; returns `202 {"document_id", "status": "queued"}` and bumps Redis `cache_version` after indexing.
- `GET /api/documents/{id}/status` (`X-API-Key` required) — Returns `queued | processing | indexed | failed`.

---

## Security Model

1. **Three-Layer Read-Only SQL**:
   - **AST validation (`sql_guardrails.py`)**: `sqlglot` parses Postgres AST and walks every node, rejecting DML/DDL (even inside `WITH` CTEs), stacked queries, `SELECT ... INTO`, `FOR UPDATE/SHARE`, schema-qualified tables, `pg_*`/`lo_*`/`dblink*` functions, and unknown tables while enforcing `LIMIT`.
   - **Transaction isolation (`sql_server.py`)**: Executes inside `SET TRANSACTION READ ONLY` with `SET LOCAL statement_timeout = 5000` and caps output size.
   - **Database role (`init.sql`)**: `readonly_agent` only has `SELECT` on the 5 business tables with `default_transaction_read_only = on` and `statement_timeout = '5s'`.
2. **Server-Only API Key**: `APP_API_KEY` is validated with `hmac.compare_digest` and rate-limited via Redis fixed windows (`RATE_LIMIT_PER_MIN`). Next.js proxies attach `X-API-Key` on the server so it never enters the browser bundle.
3. **Prompt Injection Defense**: Retrieved chunks and SQL rows are wrapped in `<untrusted_data>` blocks labeled as passive data in every agent prompt.

---

## Known Limitations

- Single-tenant shared `APP_API_KEY` (no per-user accounts/RBAC).
- In-memory LangGraph checkpointer (`MemorySaver`), so conversation history resets on backend restart.
- PDF-only ingestion; no OCR for scanned image PDFs.

---

## Evaluation Results

> Run with `--fake` in CI to verify harness wiring; live metrics remain `TODO` until executed against live Gemini + Docker services (never fabricated).

| Suite | Mode | Routing Accuracy | Plan Quality | SQL Exec Accuracy | RAGAS (Faithfulness / Relevancy / Precision) |
|---|---|---|---|---|---|
| Routing (`--planner on`) | Live | `TODO` | `TODO` | — | — |
| Routing (`--planner off`) | Live | `TODO` | `TODO` | — | — |
| SQL Execution | Live | — | — | `TODO` | — |
| RAGAS | Live | — | — | — | `TODO` / `TODO` / `TODO` |

See [`docs/PROGRESS_GUIDE.md`](./docs/PROGRESS_GUIDE.md) for a plain-English walkthrough of the codebase and [`docs/DEPLOY.md`](./docs/DEPLOY.md) for EC2 + S3 + Vercel deployment steps.
