# Agentic MCP RAG-SQL Router — Complete Project Blueprint


## 1. Project Overview & Real-World Use Case

### What It Does

The **Agentic MCP RAG-SQL Router** is an enterprise AI copilot that answers complex business questions by seamlessly combining **unstructured company documents** (PDFs, policies, SOPs) and **structured live database records** (PostgreSQL tables).

Instead of building another basic "Chat with PDF" demo, this system uses a **LangGraph Agentic Router** connected to two custom **Model Context Protocol (MCP)** servers:

1. **RAG MCP Server:** Performs hybrid search (dense vector + BM25 keyword search) over enterprise documents stored in AWS S3 and indexed in Qdrant.

2. **SQL MCP Server:** Inspects database schemas and executes strictly **read-only SQL queries** against PostgreSQL, protected by security guardrails that block destructive operations (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`).

### Demo Domain: E-Commerce Operations Copilot

To make the project immediately intuitive during demos and interviews, seed it with a realistic **E-Commerce Operations** dataset:

* **Unstructured Data (PDFs in S3 → Qdrant):** Return & Refund Policy, Shipping & SLA Guidelines, Warranty Terms, Vendor Escalation SOP.

* **Structured Data (PostgreSQL):** `customers`, `orders`, `refunds`, `products`, `support_tickets`.

**Example Queries the System Handles:**

* *RAG-only:* "What is our refund policy for electronics opened after 14 days?" → Routes to **RAG MCP Server**, returns grounded answer with PDF page citations.

* *SQL-only:* "How many refunds were issued last month, and what was the total amount?" → Routes to **SQL MCP Server**, generates safe `SELECT` query, returns exact numbers.

* *Hybrid (RAG + SQL):* "Which customers had refunds exceeding \$200 last month, and did any of those violate our standard electronics return policy?" → Calls **both MCP servers**, cross-references SQL results with policy rules, and streams a unified answer with live tool-call traces.

## 2. Complete Tech Stack & \$0 Cost Breakdown

| Layer | Technology | Purpose | Cost | 
| ----- | ----- | ----- | ----- | 
| **LLM & Embeddings** | Gemini API (`gemini-3.5-flash-lite` + `gemini-embedding-001`) | Agent routing, SQL generation, answer synthesis, document embeddings | **\$0** (Free tier) | 
| **Agent Orchestration** | LangGraph + LangChain | Stateful multi-step routing, tool execution, fallback/synthesis graph | **\$0** (Open-source) | 
| **Tool Protocol** | FastMCP (Python MCP SDK) | Standardized MCP servers for RAG search and read-only SQL execution | **\$0** (Open-source) | 
| **Vector Database** | Qdrant Cloud (Free Tier) | Hybrid search (dense embeddings + sparse BM25 vectors) with metadata filtering | **\$0** (1 GB RAM / 4 GB disk) | 
| **Relational DB & Cache** | PostgreSQL + Redis (Docker) | Enterprise operational tables + Redis semantic/response caching | **\$0** (Self-hosted in Docker) | 
| **Backend API** | Python + FastAPI + Pydantic | Async REST APIs, input validation, SSE real-time token streaming | **\$0** (Open-source) | 
| **Frontend UI** | Next.js (TypeScript) + Tailwind CSS | Chat UI, live SSE streaming, MCP tool-call trace panel, PDF upload, citations | **\$0** (Vercel Hobby) | 
| **Observability** | LangFuse (Hobby Tier) | End-to-end LLM tracing, latency breakdown, token usage, prompt logs | **\$0** (50k units/mo free) | 
| **Testing & Evals** | `pytest` + RAGAS | Automated unit/API testing + faithfulness/relevancy RAG evaluation | **\$0** (Open-source) | 
| **Cloud & CI/CD** | AWS (EC2 `t3.small` + S3) + Docker Compose + GitHub Actions | Raw PDF storage (S3), containerized backend hosting (EC2), automated test & deploy | **\~\$2–$5** (covered by AWS credits) | 

## 3. High-Level System Architecture

```
+-------------------------------------------------------------------+
|                     Next.js (TypeScript) UI                       |
|   [Chat Interface]  [Live MCP Trace Panel]  [PDF Upload Drawer]   |
+---------------------------------+---------------------------------+
                                  | HTTPS (REST + SSE Stream)
                                  v
+-------------------------------------------------------------------+
|                 FastAPI Backend (AWS EC2 / Docker)                |
|   - Pydantic Request/Response Validation                          |
|   - Redis Cache Layer (Check cached Q&A / rate limiting)          |
|   - SSE Token & Event Streamer                                    |
+----------------+--------------------------------+-----------------+
                 |                                |
     (PDF Upload)|                                |(User Query)
                 v                                v
   +---------------------------+     +------------------------------+
   |    Ingestion Pipeline     |     |   LangGraph Agentic Router   |
   |  1. Save raw PDF -> S3    |     |  - Intent Classifier         |
   |  2. Parse & Chunk         |     |  - Tool Planner              |
   |  3. Embed -> Qdrant       |     |  - Response Synthesizer      |
   +-------------+-------------+     +------+----------------+------+
                 |                          |                |
                 |             (MCP Client) |                | (MCP Client)
                 |                          v                v
                 |             +------------------+  +-------------------+
                 |             |  RAG MCP Server  |  |  SQL MCP Server   |
                 |             |    (FastMCP)     |  |     (FastMCP)     |
                 |             | - Hybrid Search  |  | - Schema Reader   |
                 |             | - Metadata Cites |  | - SQL Guardrails  |
                 |             +--------+---------+  +---------+---------+
                 |                      |                      |
                 v                      v                      v
        +-----------------+    +-----------------+    +-----------------+
        |     AWS S3      |    |  Qdrant Cloud   |    |   PostgreSQL    |
        | (Raw PDF Docs)  |    | (Hybrid Vectors)|    | (Read-Only User)|
        +-----------------+    +-----------------+    +-----------------+
                                        ^
                                        | (Traces & Evals)
                               +--------+--------+
                               |    LangFuse     |
                               +-----------------+


```

## 4. Deep Dive: How Every Component Is Built

### 4.1 Document Ingestion Pipeline (`backend/ingestion/`)

1. User uploads a PDF through the Next.js UI → `POST /api/documents/upload`.

2. FastAPI uploads the raw file to an **AWS S3** bucket (`s3://your-bucket/docs/{doc_id}.pdf`) using `boto3`.

3. `pypdf` or `pymupdf` extracts text page-by-page while preserving `filename` and `page_number` metadata.

4. Text is split using `RecursiveCharacterTextSplitter` (chunk size: `800` chars, overlap: `150` chars).

5. Each chunk is converted into:

   * **Dense Vector:** via `gemini-embedding-001`.

   * **Sparse Vector (BM25):** via `fastembed` (lightweight CPU BM25 encoder—no GPU needed).

6. Both vectors + metadata (`doc_name`, `page`, `s3_key`, `chunk_text`) are upserted into a **Qdrant** collection configured for hybrid search (Reciprocal Rank Fusion / RRF).

### 4.2 MCP Server 1: Hybrid RAG Server (`mcp_servers/rag_server.py`)

Built with Python's **`FastMCP`** library, exposing standardized MCP tools:

* **`search_documents(query: str, top_k: int = 5)`**

  * Embeds the query (dense + BM25 sparse).

  * Queries Qdrant using hybrid prefetch + RRF fusion.

  * Returns structured JSON chunks with exact source filename, page number, and relevance score.

* **`list_indexed_documents()`**

  * Lists available enterprise documents so the agent knows what policies/SOPs exist before searching.

### 4.3 MCP Server 2: Read-Only SQL Server (`mcp_servers/sql_server.py`)

Built with **`FastMCP`**, designed with **defense-in-depth security**:

* **Database-Level Guardrail:** Connects to PostgreSQL using a dedicated `readonly_agent` role that only has `SELECT` privileges (no `INSERT`, `UPDATE`, `DELETE`, `DROP`, `TRUNCATE`, or `ALTER`).

* **Application-Level Guardrail (AST Validation):** Uses **`sqlglot`** (Python SQL parser) before running any query:

  * Parses the SQL into an AST and verifies the root statement is strictly `exp.Select`.

  * Rejects multi-statement queries (`;`), DDL/DML commands, and system table access (`pg_catalog`, `information_schema` outside the schema tool).

  * Enforces an automatic `LIMIT 50` if the LLM forgets to include one.

* **Exposed MCP Tools:**

  * `get_database_schema()` → Returns table names, column types, and foreign-key relationships.

  * `run_read_only_query(sql: str)` → Validates SQL via `sqlglot`, executes against PostgreSQL, and returns JSON rows (or a clean error message so the agent can self-correct once).

### 4.4 LangGraph Agentic Router (`backend/agent/graph.py`)

A stateful `StateGraph` with typed `AgentState` (`messages`, `route`, `rag_context`, `sql_result`, `tool_traces`, `citations`, `final_answer`):

1. **`router_node`:** Uses Gemini with structured output (Pydantic schema) to classify the query into `rag`, `sql`, `hybrid`, or `direct`.

2. **Conditional Routing:**

   * `rag` → calls `rag_mcp_node`.

   * `sql` → calls `sql_mcp_node`.

   * `hybrid` → calls `rag_mcp_node` and `sql_mcp_node` (can run sequentially or in parallel).

   * `direct` → skips tools and goes straight to `synthesizer_node`.

3. **`sql_mcp_node` (with Self-Correction):** Fetches schema, generates SQL, calls `run_read_only_query`. If PostgreSQL returns a syntax error, retries **once** with the error message fed back to the LLM.

4. **`synthesizer_node`:** Combines retrieved RAG chunks and SQL rows, generates a concise grounded answer with inline citations (e.g., `[Refund_Policy.pdf, p. 2]`), and streams tokens back.

### 4.5 FastAPI Backend, Redis Caching & SSE Streaming (`backend/api/`)

* **`POST /api/chat/stream`:**

  * Checks **Redis** for a cached response matching the normalized query hash (TTL: 10 minutes). If cache hit, streams cached answer immediately with a `cache_hit: true` event.

  * On cache miss, executes the LangGraph workflow and yields **Server-Sent Events (SSE)** in real time:

    * `event: trace` → e.g., `{"step": "router", "decision": "hybrid"}` or `{"tool": "sql_mcp", "query": "SELECT ..."}`

    * `event: citation` → list of retrieved PDF chunks and page numbers

    * `event: token` → streamed LLM response chunks

    * `event: done` → latency and trace ID

* **`POST /api/documents/upload`:** Uploads PDF to S3 and triggers Qdrant indexing.

* **`GET /api/health`:** Verifies connectivity to PostgreSQL, Redis, and Qdrant.

### 4.6 Next.js (TypeScript) Frontend (`frontend/`)

Keep the UI clean, fast, and enterprise-focused:

* **Left Sidebar:** Document Upload panel (drag-and-drop PDFs to S3/Qdrant) + sample clickable queries (1 RAG, 1 SQL, 1 Hybrid) so recruiters/interviewers can test with one click.

* **Main Chat Area:** Real-time streamed markdown responses with inline citation badges.

* **Right/Collapsible Trace Panel:** Live **Agent Execution Trace** showing:

  * Route chosen (`RAG` / `SQL` / `Hybrid`)

  * Exact MCP tool called + generated SQL query (formatted in a code block)

  * Retrieved PDF source chunks with page numbers

  * Cache status (`HIT`/`MISS`) and response latency (ms)

### 4.7 Observability, Testing & Evals

* **Observability (LangFuse):** Attach the LangFuse `CallbackHandler` to LangGraph so every run logs prompt inputs, routing decisions, MCP tool latency, and token counts in your LangFuse dashboard.

* **Automated Testing (`pytest`):**

  * **Unit Tests (`tests/test_sql_guardrails.py`):** Verify that `DROP TABLE`, `DELETE FROM`, `UPDATE`, SQL injection payloads, and multi-statement queries are 100% blocked while valid `SELECT` queries pass.

  * **Unit Tests (`tests/test_chunker.py`):** Verify PDF chunking preserves page numbers and metadata.

  * **API Integration Tests (`tests/test_api.py`):** Use FastAPI `TestClient` with mocked LLM/MCP responses to verify `/api/health`, Pydantic 422 validation errors, and SSE streaming format.

* **RAG Evaluation (`evals/run_ragas.py`):**

  * Create a 20-question golden dataset (`evals/golden_dataset.json`) covering RAG, SQL, and Hybrid questions.

  * Run **RAGAS** (using Gemini as the judge) to compute **Faithfulness**, **Answer Relevancy**, and **Context Precision**, plus record **Routing Accuracy (%)** and **p95 Latency**.

  * Save the results table in your `README.md` (and cite the real numbers in interviews).

### 4.8 Docker, GitHub Actions CI/CD & AWS Deployment

* **`docker-compose.yml`:** Orchestrates `fastapi-backend`, `postgres` (auto-seeded with `init.sql`), and `redis`.

* **GitHub Actions (`.github/workflows/ci-cd.yml`):**

  * On every push/PR to `main`: installs dependencies, runs `ruff` linter, and executes `pytest`.

  * On merge to `main` (if tests pass): SSHs into **AWS EC2 (`t3.small`)**, pulls latest code, and runs `docker compose up -d --build`.

* **Frontend Deployment:** Connect the `frontend/` directory to **Vercel** (free tier) pointing `NEXT_PUBLIC_API_URL` to your EC2 backend URL.

* **AWS Cost Protection:** Immediately set an **AWS Budget Alert at \$10** in AWS Billing, and stop the EC2 instance when you aren't actively testing or interviewing.

## 5. Mock Enterprise Dataset (Ready to Seed)

### PostgreSQL Schema (`db/init.sql`)

```
CREATE TABLE customers (
    customer_id SERIAL PRIMARY KEY,
    full_name VARCHAR(100) NOT NULL,
    tier VARCHAR(20) CHECK (tier IN ('Standard', 'Silver', 'Gold')),
    region VARCHAR(50),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE products (
    product_id SERIAL PRIMARY KEY,
    sku VARCHAR(30) UNIQUE NOT NULL,
    name VARCHAR(120) NOT NULL,
    category VARCHAR(50) NOT NULL, -- 'Electronics', 'Apparel', 'Home'
    price NUMERIC(10, 2) NOT NULL
);

CREATE TABLE orders (
    order_id SERIAL PRIMARY KEY,
    customer_id INT REFERENCES customers(customer_id),
    product_id INT REFERENCES products(product_id),
    quantity INT NOT NULL,
    total_amount NUMERIC(10, 2) NOT NULL,
    status VARCHAR(30) CHECK (status IN ('Delivered', 'Shipped', 'Cancelled', 'Refunded')),
    order_date DATE NOT NULL
);

CREATE TABLE refunds (
    refund_id SERIAL PRIMARY KEY,
    order_id INT REFERENCES orders(order_id),
    refund_amount NUMERIC(10, 2) NOT NULL,
    reason TEXT NOT NULL,
    days_after_delivery INT NOT NULL,
    approved BOOLEAN NOT NULL,
    refund_date DATE NOT NULL
);


```

*(Seed \~50–100 rows using a quick Python script so aggregations, date filters, and policy-violation checks return realistic results.)*

### Sample Enterprise PDFs (`docs/sample_pdfs/`)

Generate 3 clean 2-page PDFs (using Markdown → PDF or Python `reportlab`):

1. **`Return_and_Refund_Policy.pdf`:** Electronics must be returned unopened within 14 days (or 30 days for Gold tier); refunds over \$200 require manager approval.

2. **`Shipping_and_SLA_Guidelines.pdf`:** Standard shipping 5–7 business days; Gold tier free 2-day shipping; late delivery compensation rules.

3. **`Warranty_and_Escalation_SOP.pdf`:** 1-year hardware warranty terms and support escalation matrix.

## 6. Recommended Repository Folder Structure

```
agentic-mcp-rag-sql-router/
├── .github/
│   └── workflows/
│       └── ci-cd.yml             # Runs pytest + deploys to AWS EC2
├── backend/
│   ├── api/
│   │   ├── main.py               # FastAPI app, CORS, lifespan
│   │   ├── routes.py             # /chat/stream, /documents/upload, /health
│   │   └── schemas.py            # Pydantic models
│   ├── agent/
│   │   ├── state.py              # LangGraph AgentState definition
│   │   ├── graph.py              # Router, RAG/SQL MCP nodes, synthesizer
│   │   └── prompts.py            # System prompts for router & SQL gen
│   ├── ingestion/
│   │   ├── s3_client.py          # AWS S3 upload/download helpers
│   │   └── indexer.py            # PDF parsing, chunking, Qdrant hybrid upsert
│   ├── cache/
│   │   └── redis_client.py       # Query caching & TTL logic
│   └── core/
│       └── config.py             # Pydantic BaseSettings (.env loader)
├── mcp_servers/
│   ├── rag_server.py             # FastMCP Hybrid RAG server (Qdrant)
│   ├── sql_server.py             # FastMCP Read-Only SQL server (Postgres)
│   └── sql_guardrails.py         # sqlglot AST validator
├── db/
│   ├── init.sql                  # Schema + readonly_agent role creation
│   └── seed.py                   # Generates realistic mock enterprise rows
├── evals/
│   ├── golden_dataset.json       # 20 test questions (RAG, SQL, Hybrid)
│   └── run_ragas.py              # RAGAS + routing accuracy evaluation script
├── tests/
│   ├── test_sql_guardrails.py    # Security & injection tests
│   ├── test_chunker.py           # Ingestion unit tests
│   └── test_api.py               # FastAPI TestClient integration tests
├── frontend/                     # Next.js (TypeScript) + Tailwind app
│   ├── src/app/page.tsx
│   ├── src/components/ChatPanel.tsx
│   ├── src/components/TracePanel.tsx
│   └── src/components/UploadSidebar.tsx
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
└── README.md                     # Architecture diagram + RAGAS metrics + setup


```

## 7. 4-Day Execution Plan

### Day 1: Data Layer, Ingestion & MCP Servers

* Set up free accounts: **Gemini API key**, **Qdrant Cloud cluster**, **LangFuse project**, and **AWS S3 bucket** + **\$10 AWS Billing Alert**.

* Spin up local **PostgreSQL + Redis** via `docker-compose.yml`; run `init.sql` (including the `readonly_agent` Postgres user) and `seed.py`.

* Build the S3 upload + Qdrant hybrid indexing script and index your 3 sample PDFs.

* Build and test `mcp_servers/rag_server.py` and `mcp_servers/sql_server.py` (with `sqlglot` guardrails) locally.

### Day 2: LangGraph Router, FastAPI SSE & Next.js UI

* Wire up the **LangGraph** state graph connecting to both MCP servers.

* Build the **FastAPI** backend with Pydantic validation, Redis caching, and `/api/chat/stream` SSE streaming.

* Build the **Next.js (TypeScript)** frontend with streaming chat, live MCP tool-call trace display, citation cards, and PDF upload.

### Day 3: Observability, Testing & RAGAS Evals

* Plug in **LangFuse** tracing and verify full agent traces appear in the LangFuse dashboard.

* Write **`pytest`** suites (`test_sql_guardrails.py`, `test_chunker.py`, `test_api.py`) and ensure 100% pass rate.

* Run `evals/run_ragas.py` on your 20-question golden dataset and record your Faithfulness, Answer Relevancy, Routing Accuracy, and latency metrics.

### Day 4: Docker, CI/CD, AWS Deployment & Polish

* Finalize `Dockerfile` and `docker-compose.yml` for production.

* Launch an **AWS EC2 `t3.small`** instance, configure security groups, and set up `.github/workflows/ci-cd.yml` so pushes automatically run `pytest` and deploy to EC2.

* Deploy `frontend/` to **Vercel**, test end-to-end live, and write a clean `README.md` with screenshots, architecture diagram, and eval metrics.

## 8. Final Resume Bullets & Interview Talking Points

### Resume Entry (Tailored for HCLTech Gen AI Engineer)

**Agentic MCP RAG-SQL Router** | Python, FastAPI, LangGraph, Qdrant, PostgreSQL, Redis, Next.js (TypeScript), Docker, AWS (EC2, S3)

* Architected an end-to-end Agentic RAG system using LangGraph and two custom Python MCP servers—routing queries across hybrid vector/BM25 embeddings (Qdrant + AWS S3 enterprise docs) and read-only PostgreSQL with security guardrails blocking write operations.

* Engineered an async FastAPI backend with Pydantic validation, Redis caching for inference latency and cost optimization, and SSE real-time token streaming to a Next.js (TypeScript) conversational UI showing live agent tool-call traces and cited chunks.

* Implemented automated `pytest` unit/API testing, LangFuse tracing and observability, and RAGAS evaluations (accuracy and faithfulness), containerized with Docker Compose and deployed to AWS EC2 via a GitHub Actions CI/CD pipeline.

### Key Interview Talking Points

1. **Why MCP instead of plain LangChain tools?** Decouples tool implementations from the agent runtime so any MCP-compatible client (Claude Desktop, Cursor, or another internal LangGraph agent) can reuse the exact same RAG and SQL servers without rewriting integrations.

2. **How do you prevent SQL injection / destructive queries?** Defense-in-depth: AST parsing via `sqlglot` rejects anything other than a single `SELECT` statement at the application layer, *and* the PostgreSQL connection uses a least-privilege `readonly_agent` database role.

3. **Why Hybrid Search (Vector + BM25)?** Pure vector search misses exact IDs, SKUs, and policy codes; combining dense Gemini embeddings with BM25 sparse vectors via RRF improves recall on enterprise documents.

4. **How do you control latency and LLM cost?** Redis caches repeated queries, SSE streams tokens immediately for low Time-to-First-Token (TTFT), and LangFuse tracks per-node latency and token spend.