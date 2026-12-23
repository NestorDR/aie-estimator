# AIE Estimator — Backend

Python 3.14+ FastAPI backend and Streamlit conversational UI for automated software engineering effort estimation.

See the [monorepo README](../README.md) and [documentation index](../docs/) for system architecture, Docker Compose infrastructure (`auto\dc.cmd`), API contracts, and feature guides.

## Setup

```bash
cd backend
uv sync
```

Create `src/aie_estimator/.env.dev` from [`src/aie_estimator/.env.example`](src/aie_estimator/.env.example) and configure provider API keys and infrastructure settings.

## Running Locally

All commands below assume `backend/` as the working directory:

```bash
# Apply pending PostgreSQL migrations
auto\migrate.cmd          # or: uv run python -m aie_estimator.foundation.persistence.migrate

# FastAPI backend (http://localhost:8000, Swagger UI at /docs)
auto\dev.cmd              # or: uv run aie-estimator

# Streamlit UI (http://localhost:8501)
auto\stl.cmd              # or: uv run streamlit run streamlit_app.py

# Inspect cleaned, pseudonymized historical budgets as JSON
auto\inspect-budgets.cmd  # or: uv run python -m aie_estimator.ingestion.inspect_budgets

# Compare cosine similarity between two texts via OpenAI embeddings
auto\compare_texts.cmd --1st "Backend services" --2nd "API development"
# or: uv run python scripts/compare.py --1st "Backend services" --2nd "API development"

# Compare chunking strategies on sample budgets and transcripts
auto\compare_chunkers.cmd --json --plain-text --strategies all --queries default --show-stats --show-top-k 3 --resolve-parents
# or: uv run python scripts/compare_chunkers.py --json --plain-text --strategies all --queries default --show-stats --show-top-k 3 --resolve-parents

# Run the 5 representative semantic search queries against POST /api/v1/search (optional --ingest seeds budgets_sample.json)
auto\query_examples.cmd --ingest --output output_examples_s08.txt
# or: uv run python scripts/query_examples.py --ingest --output output_examples_s08.txt
# or inside production Docker container (read-only search against running backend):
# docker compose --env-file backend/src/aie_estimator/.env.prod -f docker/docker-compose.prod.yml -p estimator-prod exec estimator python scripts/query_examples.py --base-url http://127.0.0.1:8000

# Compare vector vs. hybrid (vector + English FTS RRF) search side-by-side against POST /api/v1/search
auto\eval_hybrid_search.cmd --k 5
# or: uv run python scripts/eval_hybrid_search.py --k 5

# Verify local cross-encoder reranker model loading and sanity-pair ranking
auto\verify_reranker_s10.cmd
# or: uv run python scripts/verify_reranker_s10.py

# Benchmark vector vs. hybrid retrieval with and without cross-encoder reranking (A/B/C/D)
auto\eval_reranking_s10.cmd --runs 3 --k 5
# or: uv run python scripts/eval_reranking_s10.py --runs 3 --k 5

# Idempotently seed multi-family RAG samples (transcripts, technical docs, task_corpus budgets)
uv run python scripts/ingest_multi_index_s10.py

# Run live line-level citation verification on a transcript (optional --output saves the report)
uv run python scripts/verify_citations_s11.py --output evals/citation_report_ps11.txt

# Run the 4-metric RAGAS generation baseline on golden_generation_ps11.json
uv run python scripts/eval_ragas_ps11.py
```

## Code Quality & Tests

```bash
# Lint & format
auto\lint.cmd             # or: uv run ruff check .

# Full test suite with 85% branch coverage gate
auto\test.cmd             # or: uv run pytest --cov-fail-under=85
```
