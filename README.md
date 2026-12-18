# AIE Estimator

Monorepo for **AIE Estimator**: a Python FastAPI backend for automated software engineering effort estimation using Context-Augmented Generation (CAG) (paired with a Streamlit conversational UI), structured alongside a dedicated `frontend/` workspace for the upcoming web client.

## About

Personal repository following the [LIDR AI Engineering program](https://lidr.notion.site/ai-engineering), exploring production Generative AI: Context-Augmented Generation (CAG), multi-provider LLM routing, guardrails, semantic caching, offline corpus ingestion, and observability with Python, FastAPI, and leading LLMs.

## Overview

AIE Estimator processes software project descriptions and domain parameters (`project_type`, `detail_level`, `output_format`) to produce structured effort estimates—task phases, durations, EUR costs, and confidence scores. Historical reference estimations are injected into versioned Jinja2 system prompts as few-shot CAG context, while offline ingestion prepares audited, GDPR-pseudonymized historical budgets for RAG.

## Architecture

- **Domain** ([`backend/src/aie_estimator/domain/`](backend/src/aie_estimator/domain/)): Core estimation orchestration, LLM dispatch, conversational turns, and Actor-Critic-Boss coordination (see [Estimations Service](docs/estimations-service.md), [Actor-Critic-Boss](docs/actor-critic-boss.md)).
- **Schemas** ([`backend/src/aie_estimator/schemas/`](backend/src/aie_estimator/schemas/)): Shared Pydantic v2 data contracts across all layers (see [API Schemas](docs/api-schemas.md)).
- **Foundation** ([`backend/src/aie_estimator/foundation/`](backend/src/aie_estimator/foundation/)): Shared infrastructure—attachments, guardrails, multi-provider LLM routing, PostgreSQL + `pgvector` persistence, and versioned prompts (see [PostgreSQL Persistence](docs/postgres-persistence.md), [Prompt Engine](docs/prompt-engine.md), [Guardrails](docs/guardrails.md)).
- **Generation** ([`backend/src/aie_estimator/generation/`](backend/src/aie_estimator/generation/)): Actor-Critic-Boss agents, two-tier Redis CAG caching, conversational session state, and RAG chunking, embeddings, and semantic search (see [Semantic Caching](docs/semantic-response-caching.md), [RAG Semantic Search](docs/rag-search.md)).
- **API** ([`backend/src/aie_estimator/api/`](backend/src/aie_estimator/api/)): Versioned FastAPI HTTP routes for estimation, sessions, offline ingestion, embeddings, and semantic search (see [API Endpoints](#api-endpoints)).
- **Ingestion** ([`backend/src/aie_estimator/ingestion/`](backend/src/aie_estimator/ingestion/)): Offline corpus loading, parsing, cleaning, validation, and GDPR PII pseudonymization separated from online CAG estimation (see [Multi-Format Ingestion](docs/multi-format-ingestion.md), [CAG-RAG Boundary](docs/cag-rag-boundary.md)).
- **Configuration & Composition** ([`backend/src/aie_estimator/dependencies/`](backend/src/aie_estimator/dependencies/__init__.py)): Environment settings, centralized DI composition root, and FastAPI application factory (see [Dependency Injection & App Factory](docs/dependency-injection-and-app-factory.md)).
- **Streamlit UI** ([`backend/streamlit_app.py`](backend/streamlit_app.py)): Conversational estimation chat UI with tier adaptation, opt-in ACB review, attachments, and telemetry viewer (see [Streamlit UI](docs/streamlit-conversational-ui.md)).

### Retrieval-Augmented Generation (RAG) Workflow

```mermaid
flowchart TD
    IngestClient(["Client"]) -->|"POST /api/v1/embeddings/ingest"| Ingestor["RagIngestor (Dedup + 6 Chunkers)"]
    Ingestor -->|"Duplicate source_path"| Conflict(["409 Conflict"])
    Ingestor -->|"New document"| EmbedBatch["OpenAIEmbedder.embed_many (1536d)"]
    EmbedBatch --> PgVector[("PostgreSQL 17 + pgvector (HNSW + FTS GIN)")]
    PgVector --> IngestDone(["200 OK (document_id, chunks_created)"])

    SearchClient(["Client"]) -->|"POST /api/v1/search or /api/v1/retrieval/search"| Retriever["SemanticRetriever (Threshold + Filters)"]
    EstimateClient(["Client"]) -->|"POST /api/v1/estimate/from-transcript (API Key, Rate Limit, Idempotency)"| Reformulator["QueryReformulator (Sub-Queries + SearchFilters)"]
    Reformulator --> Retriever

    Retriever --> EmbedQuery["OpenAIEmbedder (1536d)"]
    EmbedQuery --> VectorRepo["VectorStoreRepository (vector <=> or hybrid FTS + RRF)"]
    PgVector --> VectorRepo
    VectorRepo --> Rerank["Optional CrossEncoderReranker (Top-50 to Top-k) + Diversity Cap"]
    Rerank -->|"Search routes"| SearchDone(["200 OK (SearchResponse, low_confidence)"])
    Rerank -->|"Estimate route"| Estimator["RagEstimator (XML Context -> LLM -> Citation Validation)"]
    Estimator --> EstimateDone(["200 OK (Grounded Estimate)"])
```

### Vector Store & Persistence Design Decisions

- **Raw SQL (`psycopg_pool`) + Versioned `.sql` Migrations vs. ORM**: Keeps PostgreSQL and `pgvector` DDL, operators, and query plans explicit for shared databases and performance tuning (see [PostgreSQL Persistence](docs/postgres-persistence.md)).
- **Normalized `documents` + `chunks` (`ON DELETE CASCADE`)**: Separates parent metadata from chunk rows to avoid duplication and update drift, enforce idempotent ingestion via unique `source_path`, and guarantee atomic cascade deletes.
- **Typed Columns + `JSONB` `GIN` Metadata**: Stores stable relational attributes in typed columns and flexible budget/chunk attributes in `GIN`-indexed `JSONB` so schema evolution requires zero table migrations.
- **Cosine Distance (`<=>`) with `halfvec_cosine_ops`**: Matches text-embedding directional similarity, stays safe if switching to unnormalized models, and remains strictly aligned with the HNSW operator class to prevent silent sequential-scan fallbacks.
- **Production Indexing, Hybrid RRF & Monitoring (`0004`–`0007`)**: Combines a concurrent `halfvec(1536)` HNSW index, `GIN` metadata/full-text indexes for single-CTE hybrid RRF search with transaction-scoped `hnsw.iterative_scan` and `hnsw.ef_search`, and `pg_stat_statements` monitoring (see [RAG Semantic Search](docs/rag-search.md) and [output_examples_s08.txt](backend/output_examples_s08.txt)).

### Context-Augmented Generation (CAG) Workflow

```mermaid
flowchart TD
    Client(["Client (Streamlit / API)"]) -->|"POST /api/v1/estimate"| Router["FastAPI Routers + DI"]
    Client -->|"POST /api/v1/sessions/{id}/estimate[-acb] (+ attachments)"| Attachments["Attachment Extractor (PDF / DOCX / Text)"]
    Attachments --> Router

    Router --> Guardrails["Input Guardrails (Moderation, Injection, PII)"]
    Guardrails -->|"Transactional (Tier)"| Cache{"Two-Tier Cache (Exact & Semantic)"}
    Guardrails -->|"Conversational (Tier)"| SessionCtx["Load Session (History + ProjectMetadata)"]

    Cache -->|"Cache Hit"| Response["EstimationResponse / ACBResponse"]
    Cache -->|"Cache Miss (v3)"| LLM["LLM Dispatch (LiteLLM / Native)"]
    SessionCtx -->|"Single-Pass (v3)"| LLM
    SessionCtx -->|"Opt-In ACB (v3)"| ACB["Actor-Critic-Boss Loop"]

    LLM --> OutputGuard["Output Scope Filter"]
    ACB --> OutputGuard
    OutputGuard -->|"Transactional"| CacheWrite["Dual-Write Cache"]
    OutputGuard -->|"Conversational"| MemoryUpdate["Append Turn + Update ProjectMetadata"]

    CacheWrite --> Response
    MemoryUpdate --> Response
    Response --> ClientDone(["Client (Streamlit / API)"])
```

## Project Structure

```
aie-estimator/
├── auto/                               # Root automation scripts (dc.cmd, opsx_setup.cmd, etc.)
├── backend/                            # Python FastAPI backend & Streamlit UI (see backend/README.md)
│   ├── auto/                           # Backend automation scripts (dev.cmd, stl.cmd, test.cmd, lint.cmd, migrate.cmd, etc.)
│   ├── data/                           # Versioned data catalog, synthetic seed corpus, and curated RAG samples
│   ├── evals/                          # Golden Dataset and Family 1-3 LLM evaluation harness
│   │   └── stress/                     # Synthetic 20-turn stress test scenarios and async runner for CAG
│   │       └── REPORT.md               # Stress test results and metrics
│   ├── scripts/                        # Standalone CLI utilities 
│   ├── src/
│   │   └── aie_estimator/
│   │       ├── __init__.py
│   │       ├── __main__.py             # Application CLI entry point
│   │       ├── model_catalog.py        # Dynamic model catalog resolution and ModelSpec
│   │       ├── settings.py             # Pydantic BaseSettings configuration
│   │       ├── logging.py              # Structured logging and stdlib logging bootstrap
│   │       ├── dependencies/           # Centralized Composition Root and domain-aligned DI factories
│   │       ├── server.py               # FastAPI application factory and lifespan handling
│   │       ├── telemetry.py            # OpenTelemetry TracerProvider and structlog context injection
│   │       ├── llm_profiles.yml        # LiteLLM router profiles, tiers, and telemetry config
│   │       ├── .env.example            # Example environment configuration
│   │       ├── api/                    # FastAPI HTTP route handlers
│   │       ├── domain/                 # Estimation orchestration and domain exceptions
│   │       ├── foundation/             # Attachments, guardrails, LLM dispatch, persistence, prompts
│   │       ├── generation/             # Agentic ACB, two-tier CAG caching, conversational sessions, RAG chunking, embeddings & search
│   │       ├── ingestion/              # Offline corpus ingestion pipeline boundary
│   │       ├── schemas/                # Shared Pydantic v2 data contracts across layers
│   │       └── utils/                  # Canonical time, model, Redis, and session constants
│   ├── tests/                          # Unit and integration test suites
│   ├── .dockerignore
│   ├── output_examples_s08.txt         # Captured live Session 8 semantic search baseline across 5 query categories
│   ├── pyproject.toml                  # Project metadata, dependencies, and tools config
│   ├── README.md                       # Backend package setup and commands
│   ├── streamlit_app.py                # Streamlit conversational estimation interface
│   └── uv.lock                         # Locked dependency graph
├── docker/                             # Containerization and Compose configurations
├── docs/                               # Architecture and feature guides
├── frontend/                           # Web UI client workspace (planned)
├── openspec/                           # OpenSpec specifications and archived changes
├── .gitattributes
├── .gitignore
├── .pre-commit-config.yaml
├── AGENTS.md
└── README.md                           # Monorepo documentation
```

## Requirements

- Python >= 3.14 and [`uv`](https://docs.astral.sh/uv/)
- Docker / Docker Compose (for Redis cache, Redis Insight, PostgreSQL `pgvector:pg17`, and Arize Phoenix)
- Provider API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, etc.)

## Installation & Setup

1. Clone the repository and install backend dependencies:
   ```bash
   git clone <repository-url>
   cd aie-estimator/backend
   uv sync
   ```

2. Create `backend/src/aie_estimator/.env.dev` from [`backend/src/aie_estimator/.env.example`](backend/src/aie_estimator/.env.example) and configure your API keys and runtime flags (`APP_ENV`, `LLM_MODEL`, `REDIS_HOST`, `ENABLE_OTEL_TRACING`, etc.).

## Running the Application

### Docker Compose Infrastructure

Start infrastructure services from the repository root using [`auto/dc.cmd`](auto/dc.cmd):

- **Development** (Redis `:6379`, Redis Insight `:5540`, PostgreSQL `:5432`, Arize Phoenix `:6006`, OTLP `:4317`/`4318` via [`docker/docker-compose.dev.yml`](docker/docker-compose.dev.yml)):
  ```cmd
  auto\dc.cmd dev
  ```
- **Production** (Multi-stage FastAPI image + Redis + PostgreSQL + Arize Phoenix via [`docker/docker-compose.prod.yml`](docker/docker-compose.prod.yml)):
  ```cmd
  auto\dc.cmd prod
  ```

### Local Backend Services

Run backend commands from `backend/` (see [`backend/README.md`](backend/README.md) for all local scripts):

```bash
cd backend

# Apply pending SQL migrations when POSTGRES_* credentials are configured (or `auto\migrate.cmd`)
uv run python -m aie_estimator.foundation.persistence.migrate

# Terminal 1: FastAPI backend at http://localhost:8000 (or `auto\dev.cmd`)
uv run aie-estimator

# Terminal 2: Streamlit UI at http://localhost:8501 (or `auto\stl.cmd`)
uv run streamlit run streamlit_app.py

# Compare cosine similarity between two texts via OpenAI embeddings
auto\compare_texts.cmd --1st "Backend services" --2nd "API development"
# or: uv run python scripts/compare.py --1st "Backend services" --2nd "API development"
# or: inside production Docker container
docker compose --env-file backend/src/aie_estimator/.env.prod -f docker/docker-compose.prod.yml -p estimator-prod exec estimator python scripts/compare.py --1st "Backend services" --2nd "API development"
```

![Streamlit Product Estimation Form](docs/assets/session05_streamlit_ui.png)

## API Endpoints

Interactive documentation is available at `http://localhost:8000/docs` (Swagger UI) and `http://localhost:8000/redoc` (ReDoc).

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service status and version information |
| `GET` | `/health` | Health check endpoint (`{"status": "healthy", "version": "0.1.0"}`) |
| `POST` | `/api/v1/estimate` | Generates a structured project effort estimation |
| `POST` | `/api/v1/sessions` | Creates a new conversational estimation session (`session_id`) |
| `GET` | `/api/v1/sessions/{session_id}` | Inspects session turn counts, `ProjectMetadata`, and TTL timestamps |
| `POST` | `/api/v1/sessions/{session_id}/estimate` | Executes a multi-turn `multipart/form-data` estimation with optional attachments |
| `POST` | `/api/v1/sessions/{session_id}/estimate-acb` | Executes a bounded Actor-Critic-Boss conversational estimation returning `BossTrace` |
| `POST` | `/api/v1/ingestion/runs` | Queues an offline ingestion run for an `include` catalog source (`202 Accepted`) |
| `GET` | `/api/v1/ingestion/jobs/{job_id}` | Inspects the persisted status, document count, and `validation_report` of an ingestion job |
| `POST` | `/api/v1/embeddings/ingest` | Transactional: chunks a historical budget (`structural`, `recursive`, `hierarchical`, `semantic`, `propositional`, `contextual_retrieval`), embeds chunks, persists `documents` + `chunks` atomically in PostgreSQL + `pgvector`, and returns `409 Conflict` on duplicate `source_path` (see [RAG Embedding](docs/rag-embedding.md)) |
| `POST` | `/api/v1/search` | Embeds a natural-language query and returns up to `k` (`1..50`) diversified chunks in `"vector"` (cosine `<=>`) or `"hybrid"` (vector + English full-text RRF) mode with optional bounded query transformation (`transform`), cross-encoder reranking (`rerank`), cosine-distance thresholding (`low_confidence`), per-budget soft-cap diversity, parent provenance, `SearchFilters`, and HNSW iterative scan in PostgreSQL + `pgvector` (see [RAG Semantic Search](docs/rag-search.md)) |
| `POST` | `/api/v1/retrieval/search` | Authenticated (`RETRIEVAL_API_KEY`) and rate-limited (`120/min`) semantic/hybrid chunk retrieval isolated from LLM generation (see [RAG API Security & Isolation](docs/rag-api-security.md)) |
| `POST` | `/api/v1/estimate/from-transcript` | Authenticated (`ESTIMATE_API_KEY`), rate-limited (`10/min`), and retry-safe idempotent 5-stage RAG endpoint turning a client transcript into a citation-verified hours-based `Estimate` (see [RAG API Security & Isolation](docs/rag-api-security.md)) |

See [API Schemas & Data Contracts](docs/api-schemas.md), [Conversational Sessions](docs/conversational-sessions.md), and [Multi-Format Ingestion Pipeline](docs/multi-format-ingestion.md) for payload contracts, multipart examples, and error mappings.

## Code Quality & Standards

Run from `backend/` (configuration in [`backend/pyproject.toml`](backend/pyproject.toml)):

- **Lint & Format**: `auto\lint.cmd` or `uv run ruff check .` / `uv run ruff format .`
- **Tests & Coverage**: `auto\test.cmd` or `uv run pytest --cov-fail-under=85` (omit `--cov-fail-under` for single-file runs).
- **Pre-commit** ([`.pre-commit-config.yaml`](.pre-commit-config.yaml)): `uv --directory backend run pre-commit run --all-files`.

## Documentation

Architecture and feature guides in [`docs/`](docs/):

- [Actor-Critic-Boss Role Composition](docs/actor-critic-boss.md): Bounded Actor generation, structured Critic auditing, and deterministic Boss governance.
- [API Schemas & Data Contracts](docs/api-schemas.md): Request/response schemas, validators, and HTTP 400 guardrail contracts.
- [Attachment Ingestion](docs/attachment-ingestion.md): Local `.pdf`/`.docx`/`.txt`/`.md` text extraction, budgets, and XML prompt-injection delimiting.
- [CAG-RAG Pipeline Boundary](docs/cag-rag-boundary.md): Online static/session CAG vs. offline ingestion boundary, execution model, and telemetry contracts.
- [CAG Stress Testing](docs/cag-stress-testing.md): Synthetic 20-turn scenarios, deterministic budget/drift metrics, and async stress runner.
- [Conversational Sessions](docs/conversational-sessions.md): In-memory session lifecycle, bounded sliding-window history, and `ProjectMetadata` merging.
- [Data Cleaning, Normalization & Schema Validation](docs/data-cleaning-validation.md): Tabular/text cleaning, content-hash deduplication, Pandera validation, and idempotent quarantine routing.
- [Dependency Injection & App Factory](docs/dependency-injection-and-app-factory.md): Application factory, composition root, and test dependency overrides.
- [Estimations Service & Providers](docs/estimations-service.md): Orchestration, LiteLLM/native dispatch, Instructor extraction, and multi-layer retries.
- [Guardrails & Semantic Validation](docs/guardrails.md): Input moderation/injection/PII checks and output low-confidence normalization.
- [LLM Evaluation Harness](docs/llm-evaluation.md): Golden Dataset, Family 1-3 evaluators, and isolated CLI runner.
- [Model Catalog](docs/model-catalog.md): Externalized model registry, logical profiles, and OpenAPI enrichment.
- [GDPR PII Detection & Pseudonymization](docs/pii-pseudonymization.md): Presidio/spaCy PII detection, reversible entity-consistent pseudonymization, HMAC mapping store, and GDPR Article 17 erasure.
- [Multi-Format Ingestion Pipeline](docs/multi-format-ingestion.md): Canonical `Document` contract, `loaders -> parsers -> normalizers` pipeline, and async ingestion HTTP control plane.
- [Observability](docs/observability.md): Structlog event taxonomy, OpenTelemetry context injection, and Arize Phoenix tracing.
- [PostgreSQL Persistence](docs/postgres-persistence.md): Async `psycopg_pool` lifecycle with `pgvector` support, versioned `.sql` migrations, and relational/vector repositories.
- [Prompt Engine](docs/prompt-engine.md): Versioned Jinja2 templates and decoupled prompt/API versioning.
- [RAG API Security & Isolation](docs/rag-api-security.md): Isolated `/api/v1/retrieval/search` and `/api/v1/estimate/from-transcript` endpoints, constant-time `X-API-Key` auth, per-key rate limiting, 24h transcript-hash idempotency, and `X-Request-ID` + `log_stage` correlation.
- [RAG Chunking Strategies & Embedding Schemas](docs/rag-chunking.md): Strict `HistoricalBudget` / `TranscriptDocument` / `ChunkingResult` contracts, async `Chunker` protocol, deterministic (`structural`, `recursive`, `hierarchical`), embedding/LLM (`semantic`, `propositional`, `contextual_retrieval`), transcript topic segmentation, [strategy comparison](backend/src/aie_estimator/generation/rag/CHUNKING_COMPARISON.md), and Late Chunking ADR.
- [RAG Embedding & Tokenization](docs/rag-embedding.md): Model-aware `tiktoken` counting, async batched OpenAI embedder, centralized embedding pricing, stdlib cosine similarity CLI, and [three-pair sanity check](backend/src/aie_estimator/generation/rag/SANITY_CHECK.md).
- [RAG Grounded Generation](docs/rag-grounded-generation.md): Strict `Estimate` / `AssembleResult` schemas, XML `<source>` assembly with BPE (Byte Pair Encoding) budgeting and U-pattern ordering, `SemanticRetriever.search_by_queries`, citation/coherence validation, and `RagEstimator` orchestration.
- [RAG Query Reformulation](docs/rag-query-reformulation.md): Strict `EstimationQuery` / `ReformulationResult` contracts, versioned `query_reformulation/v1` templates, `QueryReformulator` with per-capability sub-query decomposition, conservative `SearchFilters` projection, and logged degraded rewrite fallback.
- [RAG Semantic Search](docs/rag-search.md): `QueryTransformer`, `fusion.py` (`reciprocal_rank_fusion`, `round_robin_merge`), `SemanticRetriever`, `POST /api/v1/search` (`"vector"` and `"hybrid"` RRF modes, optional query transformation and cross-encoder reranking), cosine-distance thresholding (`low_confidence`), per-budget soft-cap diversity, parent provenance, `SearchFilters`, HNSW `iterative_scan`, and verification CLIs.
- [Reasoning Profiles](docs/reasoning-profiles.md): Reasoning effort normalization, two-level failover, and credential pruning.
- [Semantic Response Caching](docs/semantic-response-caching.md): Tier 1 exact SHA-256 cache, Tier 2 RediSearch vector cache, and shadow mode.
- [Streamlit UI](docs/streamlit-conversational-ui.md): Session-only conversational chat UI, tier adaptation, ACB review toggle, multi-file upload, 404 recovery, and telemetry inspection.
- [Testing Guidelines](docs/testing.md): Suite layout, shared fixtures, coverage gate, and Windows async execution policy.
- [User Tier Adaptation](docs/user-tier-adaptation.md): Stakeholder tier resolution, `TIER_CONFIG` registry, modular `v3` templates, and tier-specific schemas.
- [Versioned Data Catalog](docs/data-catalog.md): Audited YAML source catalog, filesystem census inspection, and Markdown audit reporting.

## CAG Stress Baseline and Conclusions

Where does Context-Augmented Generation (CAG) start breaking? Live stress tests show that per-turn cost stays low with fast, low-cost models, but response times degrade as conversation history grows, large documents get truncated, and early project facts become fragile when metadata extraction misses them. Explore the exact breaking points and tables in the [CAG Baseline Stress Test Report](backend/evals/stress/REPORT.md).
