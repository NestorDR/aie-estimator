# tests/integration/test_live_postgres_ingestion.py

"""
Opt-in live PostgreSQL end-to-end integration tests.

Verifies idempotent SQL migrations (0001-0007), FastAPI ingestion job lifecycle
(POST /runs -> GET /jobs/{job_id}), quarantine upserts, hashed pseudonym mapping
persistence with source_names provenance, GDPR Article 17 CLI erasure, and
pgvector extension/schema/HNSW halfvec index/pool codecs/GUC isolation/monitoring views against a running estimator-postgres container.
"""

# --- Python Standard Library ---
import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
import sys
from typing import Any
from uuid import UUID

# --- Third Party Libraries ---
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pgvector import HalfVector, Vector
import psycopg
from psycopg_pool import AsyncConnectionPool
import pytest

# --- App modules ---
from aie_estimator.dependencies import get_embedder
from aie_estimator.foundation.persistence.database import close_pool, open_pool
from aie_estimator.foundation.persistence.migrate import apply_migrations
from aie_estimator.foundation.persistence.repositories.vector_store import (
    EMBEDDING_DIMENSIONS,
    ChunkInsert,
    DuplicateDocumentError,
    VectorStoreRepository,
    _build_hybrid_search_query,
)
from aie_estimator.ingestion.pii.forget import main as forget_main
from aie_estimator.ingestion.pii.pseudonymizer import compute_pii_hash, resolve_pii_salt
from aie_estimator.schemas.search import SearchFilters
from aie_estimator.server import create_app
from aie_estimator.settings import Environment, Settings

pytestmark = pytest.mark.live_db


class _StubEmbedder:
    """Deterministic embedder returning a fixed vector to avoid OpenAI API calls during live DB tests."""

    def __init__(self, vector: list[float]) -> None:
        self._vector = vector

    async def embed_one(self, _text: str) -> list[float]:
        return self._vector

    async def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [self._vector for _ in texts]


@pytest.fixture(scope="module")
def live_db_config() -> tuple[Settings, dict[str, str | int]]:
    """
    Provide dev PostgreSQL settings and kwargs after verifying idempotent schema migrations.

    :return: Tuple of ``(dev_settings, conn_kwargs)``.
    """
    dev_settings = Settings(app_env=Environment.DEV)
    conn_kwargs = dev_settings.get_database_kwargs()
    if conn_kwargs is None:
        pytest.skip("POSTGRES_PASSWORD is not configured for live PostgreSQL verification.")

    apply_migrations(conn_kwargs)
    assert apply_migrations(conn_kwargs) == []
    return dev_settings, conn_kwargs


def test_live_postgres_migrations_ingestion_and_forget_cli(
    live_db_config: tuple[Settings, dict[str, str | int]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN a running PostgreSQL instance configured in .env.dev
    WHEN migrations, POST /api/v1/ingestion/runs, GET /api/v1/ingestion/jobs/{job_id},
         and the forget CLI run end-to-end
    THEN migrations are idempotent, job/quarantine/mapping rows persist, and forget erases the mapping.

    :param live_db_config: Migrated live PostgreSQL settings and connection kwargs.
    :param monkeypatch: Pytest monkeypatch fixture.
    :param capsys: Pytest stdout/stderr capture fixture.
    """
    dev_settings, conn_kwargs = live_db_config

    # Isolate live verification to PostgreSQL: disable Redis caches and OTel so containers aren't required,
    # and instantiate TestClient after monkeypatch (the shared `client` fixture starts lifespan beforehand).
    monkeypatch.setenv("APP_ENV", "dev")
    monkeypatch.setenv("ENABLE_EXACT_CACHE", "false")
    monkeypatch.setenv("ENABLE_SEMANTIC_CACHE", "false")
    monkeypatch.setenv("ENABLE_OTEL_TRACING", "false")
    monkeypatch.setenv("QUERY_TRANSFORM_ENABLED", "false")
    monkeypatch.setenv("ROUTING_ENABLED", "false")
    monkeypatch.setenv("RERANKER_ENABLED", "false")

    # Capture DB clock before the run so `finally` deletes only mappings created by this test.
    with psycopg.connect(**conn_kwargs) as conn:
        row = conn.execute("SELECT now();").fetchone()
        assert row is not None
        test_started_at: datetime = row[0]

    job_id: UUID | None = None
    backend_options = {"loop_factory": asyncio.SelectorEventLoop} if sys.platform == "win32" else None
    try:
        with TestClient(create_app(), backend_options=backend_options) as client:
            run_response = client.post("/api/v1/ingestion/runs", json={"source_name": "historical_budgets"})
            assert run_response.status_code == 202
            job_id = UUID(run_response.json()["job_id"])

            job_response = client.get(f"/api/v1/ingestion/jobs/{job_id}")
            assert job_response.status_code == 200
            job_payload = job_response.json()
            assert job_payload["status"] == "completed"
            assert job_payload["documents_count"] == 2
            assert job_payload["validation_report"] is not None

        with psycopg.connect(**conn_kwargs) as conn:
            quarantine_row = conn.execute(
                "SELECT count(*) FROM public.quarantined_records WHERE job_id = %s;",
                (job_id,),
            ).fetchone()
            assert quarantine_row is not None and quarantine_row[0] >= 1

            target_hash = compute_pii_hash("Laura Miller", resolve_pii_salt(dev_settings))
            mapping_row = conn.execute(
                "SELECT source_names FROM public.pseudonym_mappings WHERE entity_type = %s AND original_hash = %s;",
                ("PERSON", target_hash),
            ).fetchone()
            assert mapping_row is not None
            assert "historical_budgets" in mapping_row[0]

            exit_code = forget_main(["--entity-type", "PERSON", "--value", "Laura Miller"])
            assert exit_code == 0
            assert "erased" in capsys.readouterr().out

            deleted_row = conn.execute(
                "SELECT 1 FROM public.pseudonym_mappings WHERE entity_type = %s AND original_hash = %s;",
                ("PERSON", target_hash),
            ).fetchone()
            assert deleted_row is None
    finally:
        # Deleting the job row cascades to `quarantined_records` via FK ON DELETE CASCADE.
        with psycopg.connect(**conn_kwargs) as conn, conn.transaction():
            if job_id is not None:
                conn.execute("DELETE FROM public.ingestion_jobs WHERE job_id = %s;", (job_id,))
            conn.execute("DELETE FROM public.pseudonym_mappings WHERE created_at >= %s;", (test_started_at,))


def test_live_postgres_pgvector_schema(
    live_db_config: tuple[Settings, dict[str, str | int]],
) -> None:
    """
    GIVEN a running pgvector/pgvector:pg17 instance configured in .env.dev
    WHEN migrations run
    THEN vector extension, documents/chunks columns, and all 7 indexes (relational, JSONB GIN, HNSW halfvec cosine, and FTS GIN) exist.

    :param live_db_config: Migrated live PostgreSQL settings and connection kwargs.
    """
    _, conn_kwargs = live_db_config

    with psycopg.connect(**conn_kwargs) as conn:
        assert conn.execute("SELECT extname FROM pg_extension WHERE extname = 'vector';").fetchone() == ("vector",)

        columns = {
            (table_name, column_name): (is_nullable, data_type)
            for table_name, column_name, is_nullable, data_type in conn.execute(
                "SELECT table_name, column_name, is_nullable, data_type FROM information_schema.columns "
                "WHERE table_schema = 'public' AND table_name IN ('documents', 'chunks');"
            ).fetchall()
        }
        assert {col for table, col in columns if table == "documents"} == {
            "id",
            "source_path",
            "document_type",
            "ingested_at",
            "metadata",
        }
        assert columns[("documents", "document_type")] == ("NO", "text")
        assert {col for table, col in columns if table == "chunks"} == {
            "id",
            "document_id",
            "chunk_type",
            "content",
            "embedding",
            "metadata",
            "created_at",
        }
        assert columns[("chunks", "embedding")][0] == "YES"
        assert columns[("chunks", "chunk_type")] == ("NO", "text")

        indexes = dict(
            conn.execute(
                "SELECT indexname, indexdef FROM pg_indexes "
                "WHERE schemaname = 'public' AND tablename IN ('documents', 'chunks');"
            ).fetchall()
        )
        assert {
            "ix_documents_source_path",
            "ix_documents_metadata_gin",
            "ix_chunks_document_id",
            "ix_chunks_chunk_type",
            "ix_chunks_metadata_gin",
            "ix_chunks_embedding_hnsw_halfvec_cosine",
            "ix_chunks_content_fts_gin",
        }.issubset(indexes.keys())
        assert "UNIQUE INDEX" in indexes["ix_documents_source_path"]
        assert "USING gin" in indexes["ix_documents_metadata_gin"]
        assert "USING gin" in indexes["ix_chunks_metadata_gin"]
        fts_def = indexes["ix_chunks_content_fts_gin"].lower()
        assert "using gin" in fts_def
        assert "to_tsvector('english'::regconfig, content)" in fts_def
        hnsw_def = indexes["ix_chunks_embedding_hnsw_halfvec_cosine"].lower()
        assert "using hnsw" in hnsw_def
        assert "halfvec(1536)" in hnsw_def
        assert "halfvec_cosine_ops" in hnsw_def
        assert "m='16'" in hnsw_def
        assert "ef_construction='200'" in hnsw_def
        assert " where " not in hnsw_def


@pytest.mark.anyio
async def test_live_postgres_pgvector_pool_codecs(
    live_db_config: tuple[Settings, dict[str, str | int]],
) -> None:
    """
    GIVEN a migrated pgvector/pgvector:pg17 instance configured in .env.dev
    WHEN open_pool connects and writes/reads documents and chunks inside a rolled-back transaction
    THEN Vector(1536) codecs, nullable embeddings, unique source_path, and ON DELETE CASCADE succeed.

    :param live_db_config: Migrated live PostgreSQL settings and connection kwargs.
    """
    dev_settings, _ = live_db_config
    source_path = "__live_test_pgvector__/budget.json"
    pool = await open_pool(dev_settings)
    try:
        # force_rollback=True isolates test writes without manual row-cleanup logic.
        async with pool.connection() as conn, conn.transaction(force_rollback=True):
            row = await (
                await conn.execute(
                    "INSERT INTO public.documents (source_path, document_type) VALUES (%s, %s) RETURNING id;",
                    (source_path, "historical_budget"),
                )
            ).fetchone()
            assert row is not None
            document_id = int(row[0])

            await conn.execute(
                "INSERT INTO public.chunks (document_id, chunk_type, content, embedding) VALUES (%s, %s, %s, %s);",
                (document_id, "budget_component", "embedded chunk", Vector([0.0] * 1536)),
            )
            await conn.execute(
                "INSERT INTO public.chunks (document_id, chunk_type, content, embedding) VALUES (%s, %s, %s, %s);",
                (document_id, "budget_component", "deferred embedding chunk", None),
            )

            vector_row = await (
                await conn.execute(
                    "SELECT embedding FROM public.chunks WHERE document_id = %s AND embedding IS NOT NULL;",
                    (document_id,),
                )
            ).fetchone()
            assert vector_row is not None and isinstance(vector_row[0], Vector)
            assert vector_row[0].dimensions() == 1536

            with pytest.raises(psycopg.errors.UniqueViolation):
                async with conn.transaction():
                    await conn.execute(
                        "INSERT INTO public.documents (source_path, document_type) VALUES (%s, %s);",
                        (source_path, "historical_budget"),
                    )

            await conn.execute("DELETE FROM public.documents WHERE id = %s;", (document_id,))
            remaining = await (
                await conn.execute("SELECT count(*) FROM public.chunks WHERE document_id = %s;", (document_id,))
            ).fetchone()
            assert remaining == (0,)
    finally:
        await close_pool(pool)


@pytest.mark.anyio
async def test_live_postgres_vector_store_repository(
    live_db_config: tuple[Settings, dict[str, str | int]],
) -> None:
    """
    GIVEN a migrated pgvector/pgvector:pg17 instance configured in .env.dev
    WHEN VectorStoreRepository persists, rolls back on chunk error, rejects duplicates, and searches by cosine distance
    THEN atomic persistence, rollback, DuplicateDocumentError, chunk_type storage, and ascending <=> ranking succeed.

    :param live_db_config: Migrated live PostgreSQL settings and connection kwargs.
    """
    dev_settings, _ = live_db_config
    source_path = "__live_test_vector_store__/budget.json"
    rollback_path = "__live_test_vector_store__/rollback.json"

    near_vec = [1.0, *([0.0] * (EMBEDDING_DIMENSIONS - 1))]
    far_vec = [0.0, 1.0, *([0.0] * (EMBEDDING_DIMENSIONS - 2))]

    pool = await open_pool(dev_settings)
    repo = VectorStoreRepository(pool)
    try:
        async with pool.connection() as conn:
            await conn.execute("DELETE FROM public.documents WHERE source_path LIKE '__live_test_vector_store__/%';")

        assert await repo.find_document_id(source_path) is None

        document_id = await repo.persist_document_with_chunks(
            source_path=source_path,
            document_type="historical_budget",
            doc_metadata={"budget_id": "BUD-LIVE-1", "main_technology": "live-test-repo"},
            chunks=[
                ChunkInsert(
                    chunk_type="budget_segment",
                    content="Far orthogonal segment",
                    embedding=far_vec,
                    metadata={"chunk_id": "BUD-LIVE-1::r0"},
                ),
                ChunkInsert(
                    chunk_type="budget_component",
                    content="Near matching component",
                    embedding=near_vec,
                    metadata={"chunk_id": "BUD-LIVE-1::AUTH-1"},
                ),
                ChunkInsert(
                    chunk_type="budget_parent",
                    content="Deferred embedding parent",
                    embedding=None,
                    metadata={"chunk_id": "BUD-LIVE-1::parent"},
                ),
            ],
        )

        assert await repo.find_document_id(source_path) == document_id

        with pytest.raises(DuplicateDocumentError, match=r"document_id=") as exc_info:
            await repo.persist_document_with_chunks(
                source_path=source_path,
                document_type="historical_budget",
                doc_metadata={},
                chunks=[],
            )
        assert exc_info.value.document_id == document_id

        # PostgreSQL text columns reject NUL bytes, forcing chunk executemany to fail mid-transaction.
        with pytest.raises(psycopg.DataError):
            await repo.persist_document_with_chunks(
                source_path=rollback_path,
                document_type="historical_budget",
                doc_metadata={},
                chunks=[ChunkInsert(chunk_type="budget_component", content="bad\x00chunk", embedding=near_vec)],
            )
        assert await repo.find_document_id(rollback_path) is None

        matches, filtered_candidates = await repo.search_by_cosine_distance(
            near_vec,
            k=5,
            filters=SearchFilters(main_technology="live-test-repo"),
        )
        assert filtered_candidates is not None and filtered_candidates >= 2
        doc_matches = [m for m in matches if m.document_id == document_id]
        assert [m.chunk_type for m in doc_matches] == ["budget_component", "budget_segment"]
        assert doc_matches[0].distance is not None and doc_matches[1].distance is not None
        assert doc_matches[0].distance < doc_matches[1].distance
        assert doc_matches[0].metadata["chunk_id"] == "BUD-LIVE-1::AUTH-1"
        assert doc_matches[0].source_path == source_path
        assert doc_matches[0].document_metadata["budget_id"] == "BUD-LIVE-1"
    finally:
        async with pool.connection() as conn:
            await conn.execute("DELETE FROM public.documents WHERE source_path LIKE '__live_test_vector_store__/%';")
        await close_pool(pool)


@asynccontextmanager
async def _live_search_env(
    dev_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    *,
    query_vec: list[float],
    source_prefix: str,
) -> AsyncIterator[tuple[AsyncConnectionPool, VectorStoreRepository, FastAPI, dict[str, Any] | None]]:
    """Configure isolated live PostgreSQL search state, open pool, override embedder, and clean up rows on exit."""
    monkeypatch.setenv("APP_ENV", "dev")
    monkeypatch.setenv("ENABLE_EXACT_CACHE", "false")
    monkeypatch.setenv("ENABLE_SEMANTIC_CACHE", "false")
    monkeypatch.setenv("ENABLE_OTEL_TRACING", "false")
    monkeypatch.setenv("QUERY_TRANSFORM_ENABLED", "false")
    monkeypatch.setenv("ROUTING_ENABLED", "false")
    monkeypatch.setenv("RERANKER_ENABLED", "false")

    pool = await open_pool(dev_settings)
    repo = VectorStoreRepository(pool)
    backend_options = {"loop_factory": asyncio.SelectorEventLoop} if sys.platform == "win32" else None
    app = create_app()
    app.dependency_overrides[get_embedder] = lambda: _StubEmbedder(query_vec)
    like_pattern = f"{source_prefix}%"

    try:
        async with pool.connection() as conn:
            await conn.execute("DELETE FROM public.documents WHERE source_path LIKE %s;", (like_pattern,))
        yield pool, repo, app, backend_options
    finally:
        app.dependency_overrides.clear()
        async with pool.connection() as conn:
            await conn.execute("DELETE FROM public.documents WHERE source_path LIKE %s;", (like_pattern,))
        await close_pool(pool)


@pytest.mark.anyio
async def test_live_postgres_search_endpoint(
    live_db_config: tuple[Settings, dict[str, str | int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    GIVEN a migrated pgvector/pgvector:pg17 instance configured in .env.dev
    WHEN POST /api/v1/search is called against an empty/seeded corpus with a deterministic embedder
    THEN empty corpus returns 200 with results=[] and seeded chunks return ordered by ascending <=> distance.

    :param live_db_config: Migrated live PostgreSQL settings and connection kwargs.
    :param monkeypatch: Pytest monkeypatch fixture.
    """
    dev_settings, _ = live_db_config
    source_path = "__live_test_search__/budget.json"
    near_vec = [1.0, *([0.0] * (EMBEDDING_DIMENSIONS - 1))]
    far_vec = [0.0, 1.0, *([0.0] * (EMBEDDING_DIMENSIONS - 2))]

    async with _live_search_env(
        dev_settings,
        monkeypatch,
        query_vec=near_vec,
        source_prefix="__live_test_search__/",
    ) as (pool, repo, app, backend_options):
        async with pool.connection() as conn:
            count_row = await (
                await conn.execute("SELECT count(*) FROM public.chunks WHERE embedding IS NOT NULL;")
            ).fetchone()
            has_existing_chunks = bool(count_row and count_row[0] > 0)

        with TestClient(app, backend_options=backend_options) as client:
            if not has_existing_chunks:
                empty_resp = client.post("/api/v1/search", json={"query": "OAuth2 API", "k": 5})
                assert empty_resp.status_code == 200
                assert empty_resp.json()["results"] == []

            document_id = await repo.persist_document_with_chunks(
                source_path=source_path,
                document_type="historical_budget",
                doc_metadata={"budget_id": "BUD-LIVE-SEARCH", "main_technology": "live-test-search"},
                chunks=[
                    ChunkInsert(
                        chunk_type="budget_segment",
                        content="Far orthogonal chunk",
                        embedding=far_vec,
                        metadata={"chunk_id": "BUD-LIVE-SEARCH::far"},
                    ),
                    ChunkInsert(
                        chunk_type="budget_component",
                        content="Near matching chunk",
                        embedding=near_vec,
                        metadata={"chunk_id": "BUD-LIVE-SEARCH::near"},
                    ),
                ],
            )

            search_resp = client.post(
                "/api/v1/search",
                json={
                    "query": "OAuth2 API",
                    "k": 5,
                    "distance_threshold": 2.0,
                    "filters": {"main_technology": "live-test-search"},
                },
            )
            assert search_resp.status_code == 200
            results = search_resp.json()["results"]
            distances = [item["distance"] for item in results]
            assert distances == sorted(distances)
            doc_results = [item for item in results if item["document_id"] == document_id]
            assert [item["chunk_type"] for item in doc_results] == ["budget_component", "budget_segment"]
            assert doc_results[0]["distance"] == pytest.approx(0.0)


async def _seed_filtered_search_corpus(
    repo: VectorStoreRepository,
    *,
    query_vec: list[float],
    target_vec_a: list[float],
    target_vec_b: list[float],
) -> int:
    """Seed distractor, heterogeneous transcript, and target finance documents for live filtered search tests."""
    # Insert 45 close non-matching distractor chunks (> default hnsw.ef_search=40) to exercise iterative scan.
    distractor_chunks = [
        ChunkInsert(
            chunk_type="budget_component",
            content=f"Distractor industrial chunk {idx}",
            embedding=[1.0, 0.001 * (idx + 1), *([0.0] * (EMBEDDING_DIMENSIONS - 2))],
            metadata={"chunk_id": f"DIST::{idx}"},
        )
        for idx in range(45)
    ]
    await repo.persist_document_with_chunks(
        source_path="__live_test_filtered__/distractors.json",
        document_type="historical_budget",
        doc_metadata={
            "budget_id": "BUD-DIST",
            "client_sector": "industrial",
            "main_technology": "Java",
            "year": 2021,
        },
        chunks=distractor_chunks,
    )

    # Insert a heterogeneous document with non-numeric year to verify jsonb_typeof(...) = 'number' guard.
    await repo.persist_document_with_chunks(
        source_path="__live_test_filtered__/transcript.txt",
        document_type="transcript",
        doc_metadata={
            "client_sector": "finance",
            "year": "not-a-number",
        },
        chunks=[
            ChunkInsert(
                chunk_type="transcript_topic",
                content="Discovery transcript without numeric budget bounds",
                embedding=target_vec_a,
                metadata={"chunk_id": "MTG::1"},
            )
        ],
    )

    return await repo.persist_document_with_chunks(
        source_path="__live_test_filtered__/target_finance.json",
        document_type="historical_budget",
        doc_metadata={
            "budget_id": "BUD-FIN-2024",
            "client_sector": "finance",
            "main_technology": "Python",
            "year": 2024,
        },
        chunks=[
            ChunkInsert(
                chunk_type="budget_component",
                content="Finance OAuth2 gateway",
                embedding=target_vec_a,
                metadata={"chunk_id": "BUD-FIN-2024::AUTH"},
            ),
            ChunkInsert(
                chunk_type="budget_component",
                content="Finance ledger service",
                embedding=target_vec_b,
                metadata={"chunk_id": "BUD-FIN-2024::LEDGER"},
            ),
            ChunkInsert(
                chunk_type="budget_segment",
                content="Non-component segment summary",
                embedding=query_vec,
                metadata={"chunk_id": "BUD-FIN-2024::SEG"},
            ),
        ],
    )


@pytest.mark.anyio
async def test_live_postgres_filtered_search_and_hnsw_iterative_scan(
    live_db_config: tuple[Settings, dict[str, str | int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    GIVEN a migrated pgvector/pgvector:pg17 instance with heterogeneous documents and >40 distractor chunks
    WHEN filtered searches execute via POST /api/v1/search and VectorStoreRepository with hnsw.iterative_scan
    THEN document/chunk/range predicates filter accurately, selective HNSW queries return full LIMIT k without
         truncation, SET LOCAL does not leak across pooled connections, and EXPLAIN ANALYZE uses the HNSW index.

    :param live_db_config: Migrated live PostgreSQL settings and connection kwargs.
    :param monkeypatch: Pytest monkeypatch fixture.
    """
    dev_settings, _ = live_db_config
    query_vec = [1.0, *([0.0] * (EMBEDDING_DIMENSIONS - 1))]
    target_vec_a = [0.6, 0.8, *([0.0] * (EMBEDDING_DIMENSIONS - 2))]
    target_vec_b = [0.5, 0.866, *([0.0] * (EMBEDDING_DIMENSIONS - 2))]

    async with _live_search_env(
        dev_settings,
        monkeypatch,
        query_vec=query_vec,
        source_prefix="__live_test_filtered__/",
    ) as (pool, repo, app, backend_options):
        target_doc_id = await _seed_filtered_search_corpus(
            repo,
            query_vec=query_vec,
            target_vec_a=target_vec_a,
            target_vec_b=target_vec_b,
        )

        # Verify selective filter + iterative_scan='strict_order' returns full k=2 matches without truncation.
        filter_payload: dict[str, Any] = {
            "document_types": ["historical_budget"],
            "chunk_types": ["budget_component"],
            "client_sectors": ["finance"],
            "main_technology": "Python",
            "year_min": 2023,
            "year_max": 2025,
        }
        matched, filtered_candidates = await repo.search_by_cosine_distance(
            query_vec,
            k=2,
            filters=SearchFilters.model_validate(filter_payload),
            iterative_scan="strict_order",
        )
        assert len(matched) == 2
        assert filtered_candidates == 2
        assert all(m.document_id == target_doc_id for m in matched)
        assert [m.metadata["chunk_id"] for m in matched] == ["BUD-FIN-2024::AUTH", "BUD-FIN-2024::LEDGER"]

        # Verify SET LOCAL did not leak onto pooled connections after the filtered transaction committed.
        async with pool.connection() as conn:
            guc_row = await (await conn.execute("SELECT current_setting('hnsw.iterative_scan', true);")).fetchone()
            assert guc_row is not None
            assert guc_row[0] in (None, "off")

            # Force HNSW order-by-index scan on the small dev corpus to confirm index + iterative scan execution.
            async with conn.transaction():
                await conn.execute("SET LOCAL enable_seqscan = off;")
                await conn.execute("SET LOCAL enable_sort = off;")
                await conn.execute("SET LOCAL hnsw.iterative_scan = 'strict_order';")
                plan_rows = await (
                    await conn.execute(
                        "EXPLAIN ANALYZE "
                        "SELECT c.id FROM public.chunks c INNER JOIN public.documents d ON d.id = c.document_id "
                        "WHERE c.embedding IS NOT NULL AND d.metadata @> '{\"client_sector\": \"finance\"}'::jsonb "
                        "ORDER BY (c.embedding::halfvec(1536)) <=> %s ASC LIMIT 2;",
                        (HalfVector(query_vec),),
                    )
                ).fetchall()
            assert "ix_chunks_embedding_hnsw_halfvec_cosine" in "\n".join(row[0] for row in plan_rows)

        with TestClient(app, backend_options=backend_options) as client:
            filtered_resp = client.post(
                "/api/v1/search",
                json={"query": "OAuth2 banking gateway", "k": 2, "filters": filter_payload},
            )
            assert filtered_resp.status_code == 200
            assert len(filtered_resp.json()["results"]) == 2
            assert all(item["document_id"] == target_doc_id for item in filtered_resp.json()["results"])

            no_match_resp = client.post(
                "/api/v1/search",
                json={"query": "OAuth2 banking gateway", "k": 5, "filters": {"main_technology": "COBOL"}},
            )
            assert no_match_resp.status_code == 200
            assert no_match_resp.json()["results"] == []

            invalid_resp = client.post(
                "/api/v1/search",
                json={"query": "OAuth2", "filters": {"year_min": 2025, "year_max": 2023}},
            )
            assert invalid_resp.status_code == 422


@pytest.mark.anyio
async def test_live_postgres_hybrid_search_rrf_and_dual_indexes(
    live_db_config: tuple[Settings, dict[str, str | int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    GIVEN a migrated pgvector/pgvector:pg17 instance with ix_chunks_content_fts_gin and seeded chunks
    WHEN search_hybrid and POST /api/v1/search (mode='hybrid') run across exact acronyms, FTS-only hits,
         0-hit paraphrases, and active filters with hnsw.iterative_scan
    THEN EXPLAIN uses both HNSW and GIN indexes, exact technical acronyms are boosted above closer generic vectors,
         FTS-only chunks return distance=None, 0-hit queries fall back to vector order, and filters compose cleanly.

    :param live_db_config: Migrated live PostgreSQL settings and connection kwargs.
    :param monkeypatch: Pytest monkeypatch fixture.
    """
    dev_settings, _ = live_db_config
    query_vec = [1.0, *([0.0] * (EMBEDDING_DIMENSIONS - 1))]
    close_generic_vec = [0.99, 0.141, *([0.0] * (EMBEDDING_DIMENSIONS - 2))]
    farther_fhir_vec = [0.6, 0.8, *([0.0] * (EMBEDDING_DIMENSIONS - 2))]

    async with _live_search_env(
        dev_settings,
        monkeypatch,
        query_vec=query_vec,
        source_prefix="__live_test_hybrid__/",
    ) as (pool, repo, app, backend_options):
        # Seed >40 industrial distractors mentioning FHIR R4 to verify filter + iterative_scan composition.
        await repo.persist_document_with_chunks(
            source_path="__live_test_hybrid__/industrial_distractors.json",
            document_type="historical_budget",
            doc_metadata={"client_sector": "industrial", "main_technology": "FHIR-TEST-STACK", "year": 2022},
            chunks=[
                ChunkInsert(
                    chunk_type="budget_component",
                    content=f"Industrial HL7 FHIR R4 distractor {idx}",
                    embedding=[1.0, 0.001 * (idx + 1), *([0.0] * (EMBEDDING_DIMENSIONS - 2))],
                    metadata={"chunk_id": f"HYB-DIST::{idx}"},
                )
                for idx in range(45)
            ],
        )

        target_doc_id = await repo.persist_document_with_chunks(
            source_path="__live_test_hybrid__/healthcare_fhir.json",
            document_type="historical_budget",
            doc_metadata={"client_sector": "healthcare", "main_technology": "FHIR-TEST-STACK", "year": 2024},
            chunks=[
                ChunkInsert(
                    chunk_type="budget_component",
                    content="Enterprise clinical portal architecture overview",
                    embedding=close_generic_vec,
                    metadata={"chunk_id": "HYB-HC::GENERIC"},
                ),
                ChunkInsert(
                    chunk_type="budget_component",
                    content="HL7 FHIR R4 patient and encounter mapping adapter with FHIR R4 validation",
                    embedding=farther_fhir_vec,
                    metadata={"chunk_id": "HYB-HC::FHIR"},
                ),
                ChunkInsert(
                    chunk_type="budget_component",
                    content="HL7 FHIR R4 legacy specification notes without dense embedding",
                    embedding=None,
                    metadata={"chunk_id": "HYB-HC::FTS-ONLY"},
                ),
            ],
        )

        # Verify PostgreSQL plans both ix_chunks_embedding_hnsw_halfvec_cosine and ix_chunks_content_fts_gin.
        hybrid_sql, _ = _build_hybrid_search_query(None)
        explain_sql = hybrid_sql.as_string(None)
        hv = HalfVector(query_vec)
        async with pool.connection() as conn, conn.transaction():
            await conn.execute("SET LOCAL enable_seqscan = off;")
            await conn.execute("SET LOCAL enable_sort = off;")
            plan_rows = await (
                await conn.execute(
                    f"EXPLAIN {explain_sql}",
                    {
                        "query_text": "HL7 FHIR R4",
                        "query_halfvec": hv,
                        "candidate_limit": 20,
                        "rrf_k": 60,
                        "k": 5,
                    },
                )
            ).fetchall()
        plan_text = "\n".join(row[0] for row in plan_rows)
        assert "ix_chunks_embedding_hnsw_halfvec_cosine" in plan_text
        assert "ix_chunks_content_fts_gin" in plan_text

        healthcare_filter = SearchFilters(client_sectors=["healthcare"], main_technology="FHIR-TEST-STACK")
        vector_only, vec_filtered = await repo.search_by_cosine_distance(
            query_vec,
            k=3,
            filters=healthcare_filter,
            iterative_scan="strict_order",
        )
        assert vec_filtered == 3
        assert [m.metadata["chunk_id"] for m in vector_only] == ["HYB-HC::GENERIC", "HYB-HC::FHIR"]

        hybrid_hits, hyb_filtered = await repo.search_hybrid(
            "HL7 FHIR R4",
            query_vec,
            k=3,
            filters=healthcare_filter,
            iterative_scan="strict_order",
        )
        assert hyb_filtered == 3
        assert len(hybrid_hits) == 3
        assert all(m.document_id == target_doc_id for m in hybrid_hits)
        assert hybrid_hits[0].metadata["chunk_id"] == "HYB-HC::FHIR"
        assert hybrid_hits[0].distance is not None
        assert hybrid_hits[0].score is not None
        fts_only_hit = next(m for m in hybrid_hits if m.metadata["chunk_id"] == "HYB-HC::FTS-ONLY")
        assert fts_only_hit.distance is None
        assert fts_only_hit.score == pytest.approx(1.0 / 62.0)

        # Verify SET LOCAL did not leak onto pooled connections.
        async with pool.connection() as conn:
            guc_row = await (await conn.execute("SELECT current_setting('hnsw.iterative_scan', true);")).fetchone()
            assert guc_row is not None
            assert guc_row[0] in (None, "off")

        # Stop-word-only / 0-hit FTS query degrades cleanly to vector candidate order.
        fallback_hits, _ = await repo.search_hybrid(
            "for the and with",
            query_vec,
            k=2,
            filters=healthcare_filter,
        )
        assert [m.metadata["chunk_id"] for m in fallback_hits] == ["HYB-HC::GENERIC", "HYB-HC::FHIR"]
        assert [m.score for m in fallback_hits] == pytest.approx([1.0 / 61.0, 1.0 / 62.0])

        with TestClient(app, backend_options=backend_options) as client:
            api_resp = client.post(
                "/api/v1/search",
                json={
                    "query": "HL7 FHIR R4",
                    "k": 3,
                    "mode": "hybrid",
                    "filters": {"client_sectors": ["healthcare"], "main_technology": "FHIR-TEST-STACK"},
                },
            )
            assert api_resp.status_code == 200
            body = api_resp.json()
            assert body["mode"] == "hybrid"
            assert body["results"][0]["metadata"]["chunk_id"] == "HYB-HC::FHIR"
            assert any(item["distance"] is None and item["score"] is not None for item in body["results"])


@pytest.mark.anyio
async def test_live_postgres_ef_search_isolation_and_monitoring_views(
    live_db_config: tuple[Settings, dict[str, str | int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    GIVEN a preloaded pgvector/pgvector:pg17 instance with migration 0007 applied
    WHEN VectorStoreRepository searches with ef_search=120, a forced-index scan runs, and monitoring views are queried
    THEN hnsw.ef_search does not leak across pooled connections, pg_stat_user_indexes reports idx_scan > 0,
         and pg_stat_statements is installed and queryable.

    :param live_db_config: Migrated live PostgreSQL settings and connection kwargs.
    :param monkeypatch: Pytest monkeypatch fixture.
    """
    dev_settings, _ = live_db_config
    query_vec = [1.0, *([0.0] * (EMBEDDING_DIMENSIONS - 1))]

    async with _live_search_env(
        dev_settings,
        monkeypatch,
        query_vec=query_vec,
        source_prefix="__live_test_monitoring__/",
    ) as (pool, repo, _app, _backend_options):
        await repo.persist_document_with_chunks(
            source_path="__live_test_monitoring__/budget.json",
            document_type="historical_budget",
            doc_metadata={"budget_id": "BUD-MON-1"},
            chunks=[
                ChunkInsert(
                    chunk_type="budget_component",
                    content="Monitoring verification chunk",
                    embedding=query_vec,
                    metadata={"chunk_id": "BUD-MON-1::C1"},
                ),
            ],
        )

        # Verify transaction-local set_config applies ef_search=120 without leaking across pooled connections.
        matched, filtered_candidates = await repo.search_by_cosine_distance(query_vec, k=1, ef_search=120)
        assert len(matched) == 1
        assert filtered_candidates is None

        async with pool.connection() as conn:
            guc_row = await (await conn.execute("SELECT current_setting('hnsw.ef_search', true);")).fetchone()
            assert guc_row is not None
            assert guc_row[0] in (None, "40")

            # Verify pg_stat_statements is preloaded and migration 0007 registered it as queryable.
            ext_row = await (
                await conn.execute("SELECT extname FROM pg_extension WHERE extname = 'pg_stat_statements';")
            ).fetchone()
            assert ext_row == ("pg_stat_statements",)
            preload_row = await (await conn.execute("SHOW shared_preload_libraries;")).fetchone()
            assert preload_row is not None and "pg_stat_statements" in preload_row[0]
            stmt_count_row = await (await conn.execute("SELECT count(*) FROM pg_stat_statements;")).fetchone()
            assert stmt_count_row is not None and stmt_count_row[0] >= 1

            # Force an HNSW index scan in a committed transaction so pg_stat_user_indexes increments idx_scan.
            async with conn.transaction():
                await conn.execute("SET LOCAL enable_seqscan = off;")
                await conn.execute("SET LOCAL enable_sort = off;")
                await conn.execute("SELECT set_config('hnsw.ef_search', '120', true);")
                ef_row = await (await conn.execute("SELECT current_setting('hnsw.ef_search', true);")).fetchone()
                assert ef_row == ("120",)
                await (
                    await conn.execute(
                        "SELECT c.id FROM public.chunks c "
                        "WHERE c.embedding IS NOT NULL "
                        "ORDER BY (c.embedding::halfvec(1536)) <=> %s ASC LIMIT 1;",
                        (HalfVector(query_vec),),
                    )
                ).fetchall()

            # Clear the session's cached stats snapshot so committed pg_stat_user_indexes counters are visible.
            await conn.execute("SELECT pg_stat_clear_snapshot();")
            idx_row = await (
                await conn.execute(
                    "SELECT idx_scan FROM pg_stat_user_indexes "
                    "WHERE schemaname = 'public' AND indexrelname = 'ix_chunks_embedding_hnsw_halfvec_cosine';"
                )
            ).fetchone()
            assert idx_row is not None and idx_row[0] > 0


@pytest.mark.anyio
async def test_live_postgres_retrieval_discipline(
    live_db_config: tuple[Settings, dict[str, str | int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    GIVEN a migrated pgvector/pgvector:pg17 instance with multi-budget seeded documents
    WHEN POST /api/v1/search exercises distance thresholds, hybrid lexical-only recall,
         expanded filters, parent provenance projection, and soft-cap round-robin diversity
    THEN SQL threshold pushdown, low_confidence soft-fail, lexical-only hits, expanded filters,
         provenance fields, and diversity selection all hold.

    :param live_db_config: Migrated live PostgreSQL settings and connection kwargs.
    :param monkeypatch: Pytest monkeypatch fixture.
    """
    dev_settings, _ = live_db_config
    query_vec = [1.0, *([0.0] * (EMBEDDING_DIMENSIONS - 1))]

    def _vec(angle_sin: float) -> list[float]:
        angle_cos = (1.0 - angle_sin * angle_sin) ** 0.5
        return [angle_cos, angle_sin, *([0.0] * (EMBEDDING_DIMENSIONS - 2))]

    async with _live_search_env(
        dev_settings,
        monkeypatch,
        query_vec=query_vec,
        source_prefix="__live_test_discipline__/",
    ) as (_pool, repo, app, backend_options):
        doc_a_id = await repo.persist_document_with_chunks(
            source_path="__live_test_discipline__/budget_a.json",
            document_type="historical_budget",
            doc_metadata={
                "budget_id": "DISC-A",
                "client_sector": "finance",
                "country": "ES-DISC",
                "main_technology": "Python",
                "total_estimated_hours": 400,
                "year": 2024,
            },
            chunks=[
                ChunkInsert(
                    chunk_type="budget_component",
                    content=f"Finance component {idx}",
                    embedding=_vec(0.2 + 0.05 * idx),
                    metadata={"chunk_id": f"DISC-A::C{idx}", "complexity": "high" if idx < 2 else "medium"},
                )
                for idx in range(4)
            ],
        )
        doc_b_id = await repo.persist_document_with_chunks(
            source_path="__live_test_discipline__/budget_b.json",
            document_type="historical_budget",
            doc_metadata={
                "budget_id": "DISC-B",
                "client_sector": "healthcare",
                "country": "ES-DISC",
                "main_technology": "Python",
                "total_estimated_hours": 250,
                "year": 2024,
            },
            chunks=[
                ChunkInsert(
                    chunk_type="budget_component",
                    content=f"Healthcare component {idx}",
                    embedding=_vec(0.45 + 0.05 * idx),
                    metadata={"chunk_id": f"DISC-B::C{idx}", "complexity": "high"},
                )
                for idx in range(2)
            ],
        )
        await repo.persist_document_with_chunks(
            source_path="__live_test_discipline__/budget_c.json",
            document_type="historical_budget",
            doc_metadata={
                "budget_id": "DISC-C",
                "client_sector": "industrial",
                "country": "DE-DISC",
                "main_technology": "Go",
                "total_estimated_hours": 600,
                "year": 2023,
            },
            chunks=[
                ChunkInsert(
                    chunk_type="budget_component",
                    content="Industrial telemetry pipeline with ZEBRAKEYWORD99 sensor bridge",
                    embedding=[0.0, 1.0, *([0.0] * (EMBEDDING_DIMENSIONS - 2))],
                    metadata={"chunk_id": "DISC-C::C0", "complexity": "low"},
                )
            ],
        )

        with TestClient(app, backend_options=backend_options) as client:
            # 1. A strict distance limit filters out all matches and returns low_confidence=True.
            soft_fail_resp = client.post(
                "/api/v1/search",
                json={
                    "query": "finance portal",
                    "k": 4,
                    "distance_threshold": 0.005,
                    "filters": {"country": "ES-DISC"},
                },
            )
            assert soft_fail_resp.status_code == 200
            sf_body = soft_fail_resp.json()
            assert sf_body["results"] == []
            assert sf_body["low_confidence"] is True

            # 2. In hybrid mode, a keyword-only match still returns with distance=None even when vector matches are filtered out.
            hybrid_resp = client.post(
                "/api/v1/search",
                json={
                    "query": "ZEBRAKEYWORD99",
                    "k": 3,
                    "mode": "hybrid",
                    "distance_threshold": 0.01,
                    "filters": {"country": "DE-DISC"},
                },
            )
            assert hybrid_resp.status_code == 200
            hyb_body = hybrid_resp.json()
            assert hyb_body["low_confidence"] is False
            assert len(hyb_body["results"]) == 1
            assert hyb_body["results"][0]["distance"] is None
            assert hyb_body["results"][0]["score"] is not None
            assert hyb_body["results"][0]["source_path"] == "__live_test_discipline__/budget_c.json"
            assert hyb_body["results"][0]["document_metadata"]["total_estimated_hours"] == 600

            # 3. Multiple filters, parent document metadata, and per-budget limit work together.
            diverse_resp = client.post(
                "/api/v1/search",
                json={
                    "query": "enterprise platform",
                    "k": 4,
                    "max_chunks_per_document": 2,
                    "filters": {
                        "client_sectors": ["finance", "healthcare"],
                        "chunk_types": ["budget_component"],
                        "complexity": "high",
                        "country": "ES-DISC",
                    },
                },
            )
            assert diverse_resp.status_code == 200
            div_body = diverse_resp.json()
            assert div_body["low_confidence"] is False
            assert len(div_body["results"]) == 4
            doc_ids = [item["document_id"] for item in div_body["results"]]
            assert doc_ids.count(doc_a_id) == 2
            assert doc_ids.count(doc_b_id) == 2
            assert all(item["source_path"].startswith("__live_test_discipline__/") for item in div_body["results"])
            assert all("total_estimated_hours" in item["document_metadata"] for item in div_body["results"])

            # 4. When only one budget matches, leftover chunks from that budget still fill all 4 requested slots.
            backfill_resp = client.post(
                "/api/v1/search",
                json={
                    "query": "finance portal",
                    "k": 4,
                    "max_chunks_per_document": 2,
                    "filters": {"client_sectors": ["finance"], "country": "ES-DISC"},
                },
            )
            assert backfill_resp.status_code == 200
            bf_body = backfill_resp.json()
            assert len(bf_body["results"]) == 4
            assert all(item["document_id"] == doc_a_id for item in bf_body["results"])


@pytest.mark.anyio
async def test_live_postgres_multi_family_isolation(
    live_db_config: tuple[Settings, dict[str, str | int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    GIVEN a migrated live PostgreSQL database with 0008 ix_documents_document_type and seeded multi-family rows
    WHEN repository search and POST /api/v1/search execute with single and multiple document_types
    THEN ChunkMatch.document_type projects accurately, document_types isolate families cleanly, and multi-type search merges round-robin.

    :param live_db_config: Migrated live PostgreSQL settings and connection kwargs.
    :param monkeypatch: Pytest monkeypatch fixture.
    """
    dev_settings, _ = live_db_config
    query_vec = [1.0, *([0.0] * (EMBEDDING_DIMENSIONS - 1))]

    async with _live_search_env(
        dev_settings,
        monkeypatch,
        query_vec=query_vec,
        source_prefix="__live_test_multi__/",
    ) as (pool, repo, app, backend_options):
        async with pool.connection() as conn:
            idx_row = await (
                await conn.execute(
                    "SELECT indexname FROM pg_indexes "
                    "WHERE schemaname = 'public' AND tablename = 'documents' AND indexname = 'ix_documents_document_type';"
                )
            ).fetchone()
            assert idx_row == ("ix_documents_document_type",)

        await repo.persist_document_with_chunks(
            source_path="__live_test_multi__/budget.json",
            document_type="historical_budget",
            doc_metadata={"budget_id": "MULTI-B1", "client_sector": "finance", "country": "ES-MULTI", "year": 2024},
            chunks=[
                ChunkInsert(
                    chunk_type="budget_component",
                    content="MULTIFAMILY99 budget ledger effort",
                    embedding=[0.99, 0.14, *([0.0] * (EMBEDDING_DIMENSIONS - 2))],
                    metadata={"chunk_id": "MULTI-B1::C1"},
                )
            ],
        )
        await repo.persist_document_with_chunks(
            source_path="__live_test_multi__/transcript.json",
            document_type="meeting_transcript",
            doc_metadata={"transcript_id": "MULTI-T1", "meeting_date": "2024-05-01", "country": "ES-MULTI"},
            chunks=[
                ChunkInsert(
                    chunk_type="transcript_topic",
                    content="MULTIFAMILY99 kickoff meeting transcript",
                    embedding=[0.995, 0.10, *([0.0] * (EMBEDDING_DIMENSIONS - 2))],
                    metadata={"transcript_id": "MULTI-T1", "meeting_date": "2024-05-01"},
                )
            ],
        )
        await repo.persist_document_with_chunks(
            source_path="__live_test_multi__/techdoc.json",
            document_type="technical_doc",
            doc_metadata={"doc_id": "MULTI-D1", "component": "auth", "version": "v1.0", "country": "ES-MULTI"},
            chunks=[
                ChunkInsert(
                    chunk_type="doc_section",
                    content="MULTIFAMILY99 architecture runbook",
                    embedding=[0.992, 0.12, *([0.0] * (EMBEDDING_DIMENSIONS - 2))],
                    metadata={"doc_id": "MULTI-D1", "component": "auth", "version": "v1.0"},
                )
            ],
        )

        # Repository projection checks across both vector and hybrid paths.
        vec_matches, vec_filtered = await repo.search_by_cosine_distance(
            query_vec,
            k=5,
            filters=SearchFilters(country="ES-MULTI"),
        )
        assert vec_filtered == 3
        assert {m.document_type for m in vec_matches} == {"historical_budget", "meeting_transcript", "technical_doc"}

        hyb_matches, hyb_filtered = await repo.search_hybrid(
            "MULTIFAMILY99",
            query_vec,
            k=5,
            filters=SearchFilters(country="ES-MULTI"),
        )
        assert hyb_filtered == 3
        assert {m.document_type for m in hyb_matches} == {"historical_budget", "meeting_transcript", "technical_doc"}

        with TestClient(app, backend_options=backend_options) as client:
            budgets_only = client.post(
                "/api/v1/search",
                json={
                    "query": "MULTIFAMILY99",
                    "k": 5,
                    "filters": {"document_types": ["historical_budget"], "country": "ES-MULTI"},
                },
            )
            assert budgets_only.status_code == 200
            b_body = budgets_only.json()
            assert b_body["routing_level"] == "explicit"
            assert b_body["document_types_searched"] == ["historical_budget"]
            assert len(b_body["results"]) == 1
            assert b_body["results"][0]["document_type"] == "historical_budget"

            multi_resp = client.post(
                "/api/v1/search",
                json={
                    "query": "MULTIFAMILY99",
                    "k": 5,
                    "temporal_decay": False,
                    "filters": {
                        "document_types": ["meeting_transcript", "technical_doc"],
                        "country": "ES-MULTI",
                    },
                },
            )
            assert multi_resp.status_code == 200
            m_body = multi_resp.json()
            assert m_body["routing_level"] == "explicit"
            assert m_body["document_types_searched"] == ["meeting_transcript", "technical_doc"]
            assert [item["document_type"] for item in m_body["results"]] == [
                "meeting_transcript",
                "technical_doc",
            ]


@pytest.mark.anyio
async def test_live_postgres_tech_stack_family_years_and_zero_cardinality(
    live_db_config: tuple[Settings, dict[str, str | int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    GIVEN live PostgreSQL with pgvector >= 0.8.0 and multi-family rows including tech_stack arrays
    WHEN tech_stack OR-overlap, family-aware year_min/year_max, and zero-match filters execute
    THEN pgvector >= 0.8.0 is confirmed, tech_stack matches arrays, 2019-06-01 transcript is excluded while
         technical_doc passes through, and zero-match returns filtered_candidates == 0 in one round-trip.

    :param live_db_config: Migrated live PostgreSQL settings and connection kwargs.
    :param monkeypatch: Pytest monkeypatch fixture.
    """
    dev_settings, _ = live_db_config
    query_vec = [1.0, *([0.0] * (EMBEDDING_DIMENSIONS - 1))]

    async with _live_search_env(
        dev_settings,
        monkeypatch,
        query_vec=query_vec,
        source_prefix="__live_test_s10_6__/",
    ) as (pool, repo, _app, _backend_options):
        async with pool.connection() as conn:
            ver_row = await (
                await conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
            ).fetchone()
            assert ver_row is not None
            version_parts = tuple(int(part) for part in str(ver_row[0]).split(".")[:3])
            assert version_parts >= (0, 8, 0)

        await repo.persist_document_with_chunks(
            source_path="__live_test_s10_6__/budget_2024.json",
            document_type="historical_budget",
            doc_metadata={"budget_id": "S106-B1", "country": "ES-S106", "year": 2024},
            chunks=[
                ChunkInsert(
                    chunk_type="budget_component",
                    content="FastAPI authentication microservice",
                    embedding=[0.99, 0.14, *([0.0] * (EMBEDDING_DIMENSIONS - 2))],
                    metadata={"chunk_id": "S106-B1::C1", "tech_stack": ["python", "fastapi"]},
                )
            ],
        )
        await repo.persist_document_with_chunks(
            source_path="__live_test_s10_6__/transcript_2019.json",
            document_type="meeting_transcript",
            doc_metadata={"transcript_id": "S106-T-OLD", "meeting_date": "2019-06-01", "country": "ES-S106"},
            chunks=[
                ChunkInsert(
                    chunk_type="transcript_topic",
                    content="Legacy 2019 kickoff transcript",
                    embedding=[0.995, 0.10, *([0.0] * (EMBEDDING_DIMENSIONS - 2))],
                    metadata={"transcript_id": "S106-T-OLD", "meeting_date": "2019-06-01"},
                )
            ],
        )
        await repo.persist_document_with_chunks(
            source_path="__live_test_s10_6__/transcript_2024.json",
            document_type="meeting_transcript",
            doc_metadata={"transcript_id": "S106-T-NEW", "meeting_date": "2024-03-20", "country": "ES-S106"},
            chunks=[
                ChunkInsert(
                    chunk_type="transcript_topic",
                    content="Recent 2024 architecture transcript",
                    embedding=[0.994, 0.11, *([0.0] * (EMBEDDING_DIMENSIONS - 2))],
                    metadata={"transcript_id": "S106-T-NEW", "meeting_date": "2024-03-20"},
                )
            ],
        )
        await repo.persist_document_with_chunks(
            source_path="__live_test_s10_6__/tech_doc.json",
            document_type="technical_doc",
            doc_metadata={"doc_id": "S106-D1", "component": "auth", "version": "v4.0", "country": "ES-S106"},
            chunks=[
                ChunkInsert(
                    chunk_type="doc_section",
                    content="Undated technical reference guide",
                    embedding=[0.992, 0.12, *([0.0] * (EMBEDDING_DIMENSIONS - 2))],
                    metadata={"doc_id": "S106-D1", "component": "auth", "version": "v4.0"},
                )
            ],
        )

        stack_hits, stack_count = await repo.search_by_cosine_distance(
            query_vec,
            k=5,
            filters=SearchFilters(country="ES-S106", tech_stack=["fastapi", "rust"]),
        )
        assert stack_count == 1
        assert [m.metadata["chunk_id"] for m in stack_hits] == ["S106-B1::C1"]

        year_hits, year_count = await repo.search_by_cosine_distance(
            query_vec,
            k=10,
            filters=SearchFilters(country="ES-S106", year_min=2022, year_max=2025),
        )
        assert year_count == 3
        assert {m.document_type for m in year_hits} == {"historical_budget", "meeting_transcript", "technical_doc"}
        assert all(m.document_metadata.get("transcript_id") != "S106-T-OLD" for m in year_hits)

        zero_hits, zero_count = await repo.search_by_cosine_distance(
            query_vec,
            k=5,
            filters=SearchFilters(country="ES-S106", tech_stack=["cobol-missing"]),
        )
        assert zero_hits == []
        assert zero_count == 0
