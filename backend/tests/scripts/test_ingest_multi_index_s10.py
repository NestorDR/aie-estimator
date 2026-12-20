# tests/scripts/test_ingest_multi_index_s10.py
"""Offline unit tests for ``scripts/ingest_multi_index_s10.py`` fixture validation and idempotency."""

# --- Python Standard Library ---
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from aie_estimator.foundation.persistence.repositories.vector_store import (
    EMBEDDING_DIMENSIONS,
    DuplicateDocumentError,
    VectorStoreRepository,
)
from aie_estimator.generation.rag.chunking.helpers import build_chunk_metadata, derive_chunk_type
from aie_estimator.generation.rag.embedding.embedder import OpenAIEmbedder
from scripts import ingest_multi_index_s10


def test_prepare_transcript_and_technical_doc_fixtures_preserve_family_metadata() -> None:
    """
    GIVEN committed transcripts_sample.json and technical_docs_sample.json fixtures
    WHEN prepare_transcript_documents and prepare_technical_doc_documents parse them
    THEN counts match 5 transcripts (11 transcript_topic chunks) and 4 docs (8 doc_section chunks) with metadata on both doc and chunks.
    """
    transcript_docs = ingest_multi_index_s10.prepare_transcript_documents()
    assert len(transcript_docs) == 5
    assert sum(len(doc.chunks) for doc in transcript_docs) == 11
    for doc in transcript_docs:
        assert doc.document_type == "meeting_transcript"
        assert "meeting_date" in doc.doc_metadata
        assert all(derive_chunk_type(chunk) == "transcript_topic" for chunk in doc.chunks)
        assert all(
            build_chunk_metadata(chunk)["meeting_date"] == doc.doc_metadata["meeting_date"]
            for chunk in doc.chunks
        )

    tech_docs = ingest_multi_index_s10.prepare_technical_doc_documents()
    assert len(tech_docs) == 4
    assert sum(len(doc.chunks) for doc in tech_docs) == 8
    for doc in tech_docs:
        assert doc.document_type == "technical_doc"
        assert "component" in doc.doc_metadata
        assert "version" in doc.doc_metadata
        assert all(derive_chunk_type(chunk) == "doc_section" for chunk in doc.chunks)
        for chunk in doc.chunks:
            meta = build_chunk_metadata(chunk)
            assert meta["component"] == doc.doc_metadata["component"]
            assert meta["version"] == doc.doc_metadata["version"]


@pytest.mark.anyio
async def test_prepare_task_corpus_documents_validates_all_60_budgets_and_normalized_tech() -> None:
    """
    GIVEN committed backend/data/samples/task_corpus.json
    WHEN prepare_task_corpus_documents validates and chunks all records
    THEN all 60 budgets and 1543 components pass HistoricalBudget validation with normalized technologies and no client_metadata.name.
    """
    corpus_docs = await ingest_multi_index_s10.prepare_task_corpus_documents()
    assert len(corpus_docs) == 60
    assert sum(len(doc.chunks) for doc in corpus_docs) == 1543
    assert all(doc.document_type == "historical_budget" for doc in corpus_docs)
    assert all(derive_chunk_type(chunk, "structural") == "budget_component" for doc in corpus_docs for chunk in doc.chunks)

    raw_corpus = json.loads(ingest_multi_index_s10._TASK_CORPUS_PATH.read_text(encoding="utf-8"))
    allowed_techs = {"django", "go", "node", "java_spring", "python_fastapi", "ruby_on_rails"}
    assert {item["main_technology"] for item in raw_corpus}.issubset(allowed_techs)

    client_names = {item["client_metadata"]["name"] for item in raw_corpus}
    for doc in corpus_docs:
        assert "name" not in doc.doc_metadata
        for chunk in doc.chunks:
            assert not any(name in chunk.text for name in client_names)
            assert "name" not in build_chunk_metadata(chunk)


@pytest.mark.anyio
async def test_persist_documents_skips_existing_without_embedding_and_handles_conflict() -> None:
    """
    GIVEN 2 prepared documents where the first already exists and the second succeeds on first run
    WHEN _persist_documents runs twice
    THEN first run embeds and persists only pending docs, and second run skips all without calling embed_many.
    """
    docs = ingest_multi_index_s10.prepare_technical_doc_documents()[:2]
    existing_paths = {docs[0].source_path}

    repository = MagicMock(spec=VectorStoreRepository)
    repository.find_document_id = AsyncMock(
        side_effect=lambda sp: 101 if sp in existing_paths else None
    )

    async def _persist(**kwargs: Any) -> int:
        sp = kwargs["source_path"]
        if sp in existing_paths:
            raise DuplicateDocumentError(source_path=sp, document_id=101)
        existing_paths.add(sp)
        return 102

    repository.persist_document_with_chunks = AsyncMock(side_effect=_persist)
    embedder = MagicMock(spec=OpenAIEmbedder)
    embedder.embed_many = AsyncMock(
        return_value=[[0.1] * EMBEDDING_DIMENSIONS for _ in docs[1].chunks]
    )

    ingested_1, skipped_1, chunks_1 = await ingest_multi_index_s10._persist_documents(
        docs,
        repository=repository,
        embedder=embedder,
    )
    assert (ingested_1, skipped_1, chunks_1) == (1, 1, len(docs[1].chunks))
    embedder.embed_many.assert_awaited_once()

    embedder.embed_many.reset_mock()
    ingested_2, skipped_2, chunks_2 = await ingest_multi_index_s10._persist_documents(
        docs,
        repository=repository,
        embedder=embedder,
    )
    assert (ingested_2, skipped_2, chunks_2) == (0, 2, 0)
    embedder.embed_many.assert_not_called()


def test_main_returns_zero_on_success_and_one_on_error(capsys: pytest.CaptureFixture[str]) -> None:
    """
    GIVEN stubbed _run_ingest succeeding or raising RuntimeError
    WHEN main executes
    THEN exit code is 0 with summary on stdout or 1 with error on stderr.
    """
    async def _ok_ingest() -> tuple[int, int, int]:
        return 69, 0, 1562

    with patch.object(ingest_multi_index_s10, "_run_ingest", side_effect=_ok_ingest):
        assert ingest_multi_index_s10.main() == 0
    assert "69 ingested, 0 skipped, 1562 chunks created" in capsys.readouterr().out

    async def _fail_ingest() -> tuple[int, int, int]:
        raise RuntimeError("OPENAI_API_KEY is not configured")

    with patch.object(ingest_multi_index_s10, "_run_ingest", side_effect=_fail_ingest):
        assert ingest_multi_index_s10.main() == 1
    assert "OPENAI_API_KEY" in capsys.readouterr().err
