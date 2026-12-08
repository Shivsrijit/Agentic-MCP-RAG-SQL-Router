# Architecture & Implementation Decisions

This document records deviations from `AGENT_BUILD_SPEC.md`, API adaptations for installed library versions, and choices made where the spec left ambiguity.

## Phase 0: Scaffold
- **Package management**: `uv` was not pre-installed on the host environment, so `pip` with `pyproject.toml` and a local `.venv` is used (explicitly permitted by Section 2 of the spec).
- **Spec preservation**: `README.md` initially contained the build spec; it was copied to `AGENT_BUILD_SPEC.md` so the human-facing `README.md` can replace it in Phase 13 without losing the spec.
- **Default `EMBED_DIM` in `FAKE_MODELS=1` mode**: When `FAKE_MODELS=1` and `EMBED_DIM` is unset or empty, `Settings` defaults `embed_dim` to `768`. When `FAKE_MODELS=0`, `EMBED_DIM`, `GEMINI_API_KEY`, `GEMINI_CHAT_MODEL`, `GEMINI_EMBED_MODEL`, and `APP_API_KEY` are strictly required at startup.

## Phase 1: Database and seed data
- **Idempotent role creation**: `db/init.sql` wraps `CREATE ROLE readonly_agent` in a `DO $$ ... $$` existence check and uses `CREATE TABLE IF NOT EXISTS` so re-running against an existing DB is safe, while still granting read-only permissions and setting `default_transaction_read_only = on` and `statement_timeout = '5s'`.
- **Seed testability**: `db/seed.py` separates pure `generate_seed_data()` from `seed_database()` so data distribution invariants (Section 6.2) are verified offline via `tests/test_seed_data.py`. Docker / PostgreSQL is not installed on the build host, so live `docker compose up` and DB permission checks are deferred to an environment with Docker.

## Phase 2 & 3: SQL Guardrails & SQL MCP Server
- **sqlglot AST node names (`sqlglot==30.38.0`)**: `TRUNCATE` parses as `exp.TruncateTable` (rather than `Truncate`), `SELECT ... INTO` attaches an `exp.Into` node, `FOR UPDATE`/`FOR SHARE` attaches `exp.Lock` nodes, and unknown/PG-specific functions (`pg_sleep`, `set_config`, `current_setting`) parse as `exp.Anonymous`. Token inspection via `Postgres().tokenize` is combined with AST walking so `;` inside string literals is allowed while stacked statements or trailing `--` comments after `;` are rejected.
- **FastMCP 4.2.7 streamable HTTP**: `mcp.run(transport="streamable-http", host=..., port=8002, path="/mcp")` exposes the MCP endpoint on `/mcp`. Tool methods return plain JSON-serializable `dict` objects and never raise raw exceptions to MCP clients.

## Repository Reorganization (Post-Checkpoint 1)
- **3-folder root layout**: Reorganized the root directory to contain only `backend/`, `frontend/`, and `docs/` (plus standard root config files `.env.example`, `.gitignore`, `docker-compose.yml`, `pyproject.toml`, and a minimal root `README.md` linking into `docs/`). Moved `db/`, `mcp_servers/`, `scripts/`, and `tests/` inside `backend/`, and consolidated all markdown documentation (`AGENT_BUILD_SPEC.md`, `app_disc.md`, `DECISIONS.md`, `PROGRESS_GUIDE.md`) under `docs/`.

## Phase 4 & 5: Document Ingestion, Qdrant, & RAG MCP Server
- **Offline sparse BM25 fallback (`SimpleBM25Sparse`)**: `fastembed.SparseTextEmbedding("Qdrant/bm25")` fetches model assets from Hugging Face on first run, which fails in airgapped/offline environments. In `FAKE_MODELS=1` mode, `get_sparse_embedder()` selects `SimpleBM25Sparse` (deterministic token-frequency hashing via `zlib.crc32` preserving hyphenated policy codes like `POL-RET-14`), while live mode (`FAKE_MODELS=0`) uses `FastEmbedSparse` (`Qdrant/bm25`).
- **Qdrant collection schema**: Uses named vectors `dense` (`VectorParams`, cosine, size `EMBED_DIM`) and `sparse` (`SparseVectorParams(modifier=Modifier.IDF)`), queried with two `Prefetch` branches merged via `FusionQuery(fusion=Fusion.RRF)`.
- **In-memory Qdrant testing**: `qdrant-client` 1.20 supports `AsyncQdrantClient(":memory:")` with full sparse IDF + RRF support, allowing deterministic unit and Streamable HTTP smoke tests without a Docker Qdrant container.

## Phase 6: Agent Fast Paths & MCP Client
- **MCP client implementation**: `langchain-mcp-adapters==0.3.1` fails on import with `mcp==2.3.0` (`ImportError: cannot import name 'RequestContext' from 'mcp.shared.context'`). Per Section 2 of the spec, `backend/agent/mcp_client.py` uses `fastmcp.Client` (backed by the official `mcp` Streamable HTTP client) directly behind an `MCPClientProtocol` so unit tests can inject a stub cleanly.
- **Token streaming in LangGraph**: `synthesizer_node` streams tokens from `LLMClient.stream_text()` and dispatches `synthesizer_token` custom events via `langchain_core.callbacks.adispatch_custom_event`, which LangGraph `astream_events(..., version="v2")` emits live with `metadata.langgraph_node == "synthesizer_node"`.

## Phase 9–12: Frontend, Langfuse, Evals, and Deployment
- **Next.js status proxy & platform timeouts**: Added `frontend/src/app/api/documents/[id]/status/route.ts` alongside `/api/chat` and `/api/upload` so polling document status also keeps `APP_API_KEY` strictly server-side. `maxDuration = 60` is configured on `/api/chat` and `/api/upload` (note: Vercel Hobby tiers cap serverless execution lower than Pro/EC2; long streaming runs are safe on Pro or self-hosted Node/Docker).
- **Langfuse v5 (`langfuse==5.3.0`)**: `langfuse.langchain.CallbackHandler` accepts `public_key` and `trace_context={"trace_id": ...}`, with `langfuse_session_id` and `langfuse_tags` passed via LangGraph `config["metadata"]`. Manual MCP tool spans use `client.start_observation(..., as_type="tool")`.
- **3-folder root preservation**: Kept `backend/evals/` inside `backend/` and placed `Caddyfile` at root (instead of creating extra `evals/` or `deploy/` top-level folders) to preserve the requested `backend/`, `frontend/`, `docs/` root folder layout.






