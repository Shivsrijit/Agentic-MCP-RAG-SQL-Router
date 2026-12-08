# Build Progress & Architecture Guide (Phases 0–13 Complete)

This guide explains **everything built**, **how the pieces fit together**, and **every library and framework used** (and why), written so you can understand the whole codebase in about 10 minutes.

---

## 1. Current Status at a Glance

All phases (**Phases 0–13**) in [AGENT_BUILD_SPEC.md](./AGENT_BUILD_SPEC.md) are implemented.

| Phase | Scope | Status |
|---|---|---|
| **Phase 0** | Repo scaffold, typed config, logging, date helpers, LLM/Embedder abstraction + offline fakes | **Done** |
| **Phase 1** | PostgreSQL schema (`init.sql`), read-only DB role, deterministic demo seed script (`seed.py`), Docker Compose (`postgres` + `redis`) | **Done** |
| **Phase 2** | AST-based SQL guardrails (`sql_guardrails.py`) built test-first (TDD) | **Done** |
| **Phase 3** | Read-only SQL MCP server (`sql_server.py`) over Streamable HTTP + smoke script | **Done** |
| **Phase 4** | PDF storage (`LocalStorage`/`S3Storage`), `RecursiveCharacterTextSplitter`, Qdrant hybrid (dense + BM25) indexer, sample policy PDFs | **Done** |
| **Phase 5** | Hybrid RAG MCP server (`rag_server.py`) over Streamable HTTP (`search_documents` + `list_indexed_documents`) | **Done** |
| **Phase 6** | LangGraph fast paths (`router_node`, `rag_node`, `sql_node` with retry-once, `synthesizer_node`, `MemorySaver`, `ask.py`) | **Done** |
| **Phase 7** | FastAPI endpoints (`/api/health`, `/api/chat/stream` SSE, `/api/documents/upload` & `/status`), `X-API-Key` auth, Redis cache & rate limit | **Done** |
| **Phase 8** | Plan-and-execute loop (`planner_node`, `executor_node`, `reflector_node`) with step/replan caps & `asyncio.timeout` | **Done** |
| **Phase 9** | Next.js + Tailwind UI (`frontend/`), server-side `X-API-Key` proxies, `lib/sse.ts` + Vitest tests | **Done** |
| **Phase 10** | Optional Langfuse v5 callback handler + MCP tool spans (`backend/core/tracing.py`) | **Done** |
| **Phase 11** | 24-item golden dataset + routing, SQL execution, and RAGAS eval scripts (`backend/evals/`) | **Done** |
| **Phase 12** | Multi-stage `Dockerfile`, full `docker-compose.yml`, `Caddyfile`, GitHub Actions CI/CD, [DEPLOY.md](./DEPLOY.md) | **Done** |
| **Phase 13** | Human-facing root `README.md`, finalized `DECISIONS.md`, Definition of Done verification | **Done** |

---

## 2. Repository Layout

The root directory intentionally has only **3 folders**:

```text
.
├── backend/
│   ├── core/                     # Shared foundations (config, LLM interfaces, dates, JSON logs)
│   │   ├── config.py             # Loads & validates .env settings via pydantic-settings
│   │   ├── dates.py              # today_iso() helper with test override support
│   │   ├── llm.py                # LLMClient & Embedder protocols + Gemini + FakeLLM/FakeEmbedder
│   │   └── logging.py            # Single-line JSON logs with automatic secret redaction
│   ├── db/
│   │   ├── init.sql              # 5-table schema + locked-down `readonly_agent` role
│   │   └── seed.py               # Reproducible, idempotent demo data generator
│   ├── mcp_servers/
│   │   ├── sql_guardrails.py     # sqlglot AST validator & LIMIT rewriter
│   │   └── sql_server.py         # FastMCP server exposing schema & read-only query tools
│   ├── scripts/
│   │   └── mcp_smoke.py          # Smoke-test client speaking Streamable HTTP to MCP servers
│   └── tests/                    # Offline unit tests + @pytest.mark.integration tests
├── frontend/                     # Reserved for the Next.js + Tailwind UI (Phase 9)
├── docs/                         # All markdown docs, specs, blueprints, and decisions
├── docker-compose.yml            # Local Postgres 16 + Redis 7 services
├── pyproject.toml                # Python dependencies, ruff lint rules, pytest settings
├── .env.example                  # Template for all environment variables
└── README.md                     # Minimal index pointing here
```

---

## 3. How to Understand What's Built (10-Minute Code Tour)

### Big Picture: How a SQL Query Flows Safely

Even before the LangGraph agent is wired up, the SQL safety pipeline has **three independent layers of defense**:

```mermaid
flowchart LR
    Client["MCP Client / Agent<br/>(backend/scripts/mcp_smoke.py)"] -->|Streamable HTTP POST /mcp| Server["FastMCP SQL Server<br/>(backend/mcp_servers/sql_server.py)"]
    Server -->|"1. AST Check"| Guard["SQL Guardrails<br/>(backend/mcp_servers/sql_guardrails.py)"]
    Guard -->|"Valid SELECT + LIMIT"| Server
    Server -->|"2. SET TRANSACTION READ ONLY<br/>+ 5s timeout"| PG[("PostgreSQL 16<br/>role: readonly_agent")]
    Guard -.->|"Rejects DML / CTE delete /<br/>unknown table / pg_sleep"| Err["Structured error:<br/>ok: false, error_type: validation"]
```

1. **Layer 1 — AST Guardrails (`backend/mcp_servers/sql_guardrails.py`)**  
   Instead of brittle regexes, `validate_and_rewrite()` tokenizes and parses SQL into a PostgreSQL Abstract Syntax Tree (AST) using `sqlglot`. It walks every node in the tree and rejects:
   - Any write/DDL command (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `TRUNCATE`, `ALTER`, `COPY`, `SELECT ... INTO`), even when hidden inside a `WITH` CTE.
   - Stacked statements (`SELECT 1; DROP TABLE orders`) or trailing payloads after `;`.
   - Any table not in the 5-table allowlist (`customers`, `products`, `orders`, `refunds`, `support_tickets`) or any schema-qualified table (`pg_catalog.pg_tables`, `public.orders`).
   - Dangerous functions (`pg_sleep`, `pg_read_file`, `set_config`, `dblink`, `pg_*`, `lo_*`) and row locks (`FOR UPDATE`).
   - Missing or huge `LIMIT` clauses (injects `LIMIT 50` if absent, clamps anything over `200`).

2. **Layer 2 — MCP Server & Transaction Isolation (`backend/mcp_servers/sql_server.py`)**  
   Exposes two tools over **Streamable HTTP** (`http://0.0.0.0:8002/mcp`) using `FastMCP`:
   - `get_database_schema`: returns table columns, types, nullability, column comments, and foreign keys for the 5 allowlisted tables.
   - `run_read_only_query`: validates SQL via `sql_guardrails.py`, opens an async connection pool (`psycopg_pool`), enforces `SET TRANSACTION READ ONLY` and `SET LOCAL statement_timeout = 5000`, converts `Decimal`/`date`/`datetime` to JSON-friendly values, caps response size at 64 KB (`truncated: true` if exceeded), and never returns raw Python stack traces.

3. **Layer 3 — PostgreSQL Role Hardening (`backend/db/init.sql`)**  
   Even if someone bypassed the MCP server, the `readonly_agent` database user only has `SELECT` on the 5 business tables and has `default_transaction_read_only = on` and `statement_timeout = '5s'` set at the role level.

### Supporting Core Modules (`backend/core/` & `backend/db/`)

- **`backend/core/config.py`**: Uses `pydantic-settings` to load `.env`. When `FAKE_MODELS=0`, it fails immediately at startup if `GEMINI_API_KEY`, `GEMINI_CHAT_MODEL`, `GEMINI_EMBED_MODEL`, `EMBED_DIM`, or `APP_API_KEY` are missing. When `FAKE_MODELS=1`, it lets tests run with zero secrets.
- **`backend/core/llm.py`**: Defines two Python `Protocol` interfaces (`LLMClient` and `Embedder`) so the rest of the app never couples directly to Google's SDK.
  - Live classes (`GeminiLLM`, `GeminiEmbedder`) wrap `google-genai` with 3-try exponential backoff for rate limits/transient errors and use `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` embedding task types.
  - Fake classes (`FakeLLM`, `FakeEmbedder`) let tests script structured/text/stream responses and generate deterministic hash-based vectors completely offline.
- **`backend/core/dates.py`**: `today_iso()` injects today's date into prompts (and can be pinned in tests via `override_today("2025-05-15")`).
- **`backend/core/logging.py`**: Formats logs as single-line JSON and redacts key/token/password patterns automatically.
- **`backend/db/seed.py`**: Pure `generate_seed_data()` creates 40 customers, 25 products, 150 orders, 40 refunds, and 30 support tickets with fixed `random.Random(42)`. Refunds are anchored to both "last month" and "this month" relative to the run date and include >$200 policy violations (opened electronics, late returns, missing manager approval) plus compliant >$200 refunds so hybrid queries must discriminate.

---

## 4. Libraries & Frameworks Used (and Why)

| Library / Tool | Version Installed | Where It's Used | Why We Use It |
|---|---|---|---|
| **Pydantic & `pydantic-settings`** | `2.14.4` / `2.16.4` | `backend/core/config.py`, `llm.py` | Strict runtime validation of `.env` config and structured LLM JSON outputs. |
| **`google-genai`** | `3.8.0` | `backend/core/llm.py` | Official Google Gemini async SDK for structured JSON, text streaming, and task-typed embeddings. |
| **`sqlglot`** | `30.38.0` | `backend/mcp_servers/sql_guardrails.py` | Parses PostgreSQL into a full AST so we can safely inspect nested CTEs/subqueries and rewrite `LIMIT`s—far safer than regexes. |
| **`psycopg` (v3) & `psycopg-pool`** | `3.3.10` / `3.3.4` | `backend/db/seed.py`, `backend/mcp_servers/sql_server.py` | Modern async PostgreSQL driver + connection pooling for non-blocking DB queries. |
| **`fastmcp` & `mcp`** | `4.2.7` / `2.3.0` | `backend/mcp_servers/sql_server.py`, `backend/scripts/mcp_smoke.py` | Implements the Model Context Protocol (MCP) over Streamable HTTP so the SQL tool runs as an isolated microservice. |
| **`uvicorn` & `starlette`** | `0.56.0` / `1.10.0` | Pulled in by `fastmcp` | ASGI HTTP server powering FastMCP's `/mcp` streamable HTTP endpoint (and tested in loopback HTTP tests). |
| **`python-dotenv`** | `1.2.4` | `seed.py`, `sql_server.py`, `mcp_smoke.py` | Loads `.env` variables for standalone CLI scripts and MCP server processes. |
| **`pytest` & `pytest-asyncio`** | `9.2.0` / `1.5.0` | `backend/tests/*` | Runs async and sync unit/integration tests (`-m "not integration"` runs 100% offline). |
| **`ruff`** | `0.17.6` | Repo-wide linting | Fast Python linter & import sorter enforcing clean, consistent code style. |
| **`langchain-text-splitters`** | `1.2.0` | `backend/ingestion/indexer.py` | Splits extracted PDF pages into overlapping 800-char chunks (`150` overlap) cleanly at paragraph/sentence boundaries. |
| **`pymupdf`** | `2.2` | `backend/ingestion/indexer.py` | Fast, reliable per-page PDF text extraction keeping 1-based page numbers for citations. |
| **`qdrant-client` & `fastembed`** | `1.20.0` / `0.9.1` | `backend/ingestion/indexer.py`, `rag_server.py` | Stores named `dense` + `sparse` (BM25) vectors and runs RRF hybrid fusion; supports `:memory:` for offline tests. |
| **`reportlab` & `boto3`** | `5.1.3` / `1.44.20` | `backend/scripts/make_sample_pdfs.py`, `storage.py` | Generates the 2-page policy PDFs and provides AWS S3 object storage alongside local disk storage. |
| **`langgraph` & `langchain-core`** | `1.2.25` / `1.9.2` | `backend/agent/*` | Runs the stateful router + plan-and-execute graph with `MemorySaver` thread memory and `astream_events` v2 token streaming. |
| **`fastapi`, `sse-starlette`, `redis`** | `0.165.2` / `3.7.1` / `8.2.0` | `backend/api/*`, `backend/cache/*` | Exposes REST + SSE streaming endpoints, `X-API-Key` auth, fixed-window rate limiting, versioned cache, and upload job status. |
| **`langfuse`** | `5.3.0` | `backend/core/tracing.py` | Optional observability: LangGraph callback tracing + manual MCP tool spans when keys are set. |
| **Next.js, Tailwind, Vitest** | `15.5.x` / `4.x` / `3.2.x` | `frontend/*` | Responsive 3-pane UI, server-side `X-API-Key` proxies, streaming `fetch` SSE parser, and parser tests. |
| **Docker Compose & Caddy** | `docker-compose.yml`, `Caddyfile` | Root infra files | Runs Postgres, Redis, Qdrant, MCP servers, FastAPI, and Caddy TLS with unbuffered SSE. |

---

## 5. How to Run & Verify Right Now

Run all offline unit tests (uses `FakeLLM`, `FakeEmbedder`, fake DB pool, and a real localhost Streamable HTTP test):

```powershell
$env:FAKE_MODELS = "1"
.\.venv\Scripts\pytest.exe -m "not integration" -q
```

Run the linter:

```powershell
.\.venv\Scripts\ruff.exe check .
```

Verify config loads with zero API keys in fake mode:

```powershell
$env:FAKE_MODELS = "1"
.\.venv\Scripts\python.exe -c "from backend.core.config import settings; print(settings.fake_models, settings.resolved_embed_dim)"
```

*(When you are in an environment with Docker installed, you can also run `docker compose up -d postgres redis`, `.\.venv\Scripts\python.exe -m backend.db.seed`, and `.\.venv\Scripts\pytest.exe -m integration`.)*
