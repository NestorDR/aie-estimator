# scripts/ingest_multi_index_s10.py
"""
Idempotent CLI seed script loading multi-family RAG fixtures into PostgreSQL.

Ingests pre-segmented meeting transcripts (``transcripts_sample.json``), internal
technical documentation (``technical_docs_sample.json``), and the extended historical
budget corpus (``task_corpus.json``) into ``public.documents`` and ``public.chunks``
with family metadata stored on both tables. Checks ``find_document_id(source_path)``
before calling OpenAI embeddings so repeated runs skip existing records at zero API cost.
"""

# --- Python Standard Library ---
import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Final

# --- Third Party Libraries ---
from openai import AsyncOpenAI

# --- App modules ---
from aie_estimator.foundation.persistence.database import close_pool, open_pool
from aie_estimator.foundation.persistence.repositories.vector_store import (
    ChunkInsert,
    DuplicateDocumentError,
    VectorStoreRepository,
)
from aie_estimator.generation.rag.chunking.helpers import build_chunk_metadata, derive_chunk_type
from aie_estimator.generation.rag.chunking.structural import JSONStructuralChunker
from aie_estimator.generation.rag.embedding.embedder import OpenAIEmbedder
from aie_estimator.generation.rag.embedding.tokenizer import count_tokens
from aie_estimator.schemas.embeddings import Chunk, DocumentType, HistoricalBudget
from aie_estimator.settings import Settings

_BACKEND_DIR: Final[Path] = Path(__file__).resolve().parent.parent
_SAMPLES_DIR: Final[Path] = _BACKEND_DIR / "data" / "samples"
_TRANSCRIPTS_PATH: Final[Path] = _SAMPLES_DIR / "transcripts_sample.json"
_TECHNICAL_DOCS_PATH: Final[Path] = _SAMPLES_DIR / "technical_docs_sample.json"
_TASK_CORPUS_PATH: Final[Path] = _SAMPLES_DIR / "task_corpus.json"


@dataclass(frozen=True, slots=True)
class _PreparedDocument:
    """Normalized source document and its pre-embedded chunks awaiting persistence."""

    source_path: str
    document_type: DocumentType
    doc_metadata: dict[str, Any]
    chunks: list[Chunk]


def prepare_transcript_documents(path: Path = _TRANSCRIPTS_PATH) -> list[_PreparedDocument]:
    """
    Parse pre-segmented meeting transcripts into ``_PreparedDocument`` records.

    :param path: Path to ``transcripts_sample.json``.

    :return: List of prepared transcript documents with ``meeting_date`` on both doc and chunk metadata.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    prepared: list[_PreparedDocument] = []

    for item in raw:
        transcript_id = str(item["transcript_id"])
        meeting_date = str(item["meeting_date"])
        doc_metadata = {
            "transcript_id": transcript_id,
            "project": str(item["project"]),
            "meeting_date": meeting_date,
            "participants": list(item.get("participants", [])),
        }
        chunks: list[Chunk] = []
        for segment in item["segments"]:
            segment_id = str(segment["segment_id"])
            speakers = ", ".join(str(speaker) for speaker in segment.get("speakers", []))
            text = (
                f"[Project: {item['project']} | Date: {meeting_date}]\n"
                f"Topic: {segment['topic']}\n"
                f"{segment['text']}"
            )
            chunks.append(
                Chunk(
                    chunk_id=f"{transcript_id}::{segment_id}",
                    text=text,
                    metadata={
                        "transcript_id": transcript_id,
                        "segment_id": segment_id,
                        "topic": str(segment["topic"]),
                        "speakers": speakers,
                        "meeting_date": meeting_date,
                        "chunk_type": "transcript_topic",
                    },
                    token_count=count_tokens(text),
                )
            )

        prepared.append(
            _PreparedDocument(
                source_path=f"data/samples/{path.name}#{transcript_id}",
                document_type="meeting_transcript",
                doc_metadata=doc_metadata,
                chunks=chunks,
            )
        )
    return prepared


def prepare_technical_doc_documents(path: Path = _TECHNICAL_DOCS_PATH) -> list[_PreparedDocument]:
    """
    Parse pre-sectioned internal technical docs into ``_PreparedDocument`` records.

    :param path: Path to ``technical_docs_sample.json``.

    :return: List of prepared technical docs with ``component`` and ``version`` on both doc and chunk metadata.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    prepared: list[_PreparedDocument] = []

    for item in raw:
        doc_id = str(item["doc_id"])
        component = str(item["component"])
        version = str(item["version"])
        title = str(item["title"])
        doc_metadata = {
            "doc_id": doc_id,
            "title": title,
            "component": component,
            "version": version,
        }
        chunks: list[Chunk] = []
        for section in item["sections"]:
            section_id = str(section["section_id"])
            heading = str(section["heading"])
            text = (
                f"[{title} | Component: {component} | Version: {version}]\n"
                f"Section: {heading}\n"
                f"{section['text']}"
            )
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::{section_id}",
                    text=text,
                    metadata={
                        "doc_id": doc_id,
                        "title": title,
                        "component": component,
                        "version": version,
                        "section_id": section_id,
                        "heading": heading,
                        "chunk_type": "doc_section",
                    },
                    token_count=count_tokens(text),
                )
            )

        prepared.append(
            _PreparedDocument(
                source_path=f"data/samples/{path.name}#{doc_id}",
                document_type="technical_doc",
                doc_metadata=doc_metadata,
                chunks=chunks,
            )
        )
    return prepared


async def prepare_task_corpus_documents(path: Path = _TASK_CORPUS_PATH) -> list[_PreparedDocument]:
    """
    Validate ``task_corpus.json`` against ``HistoricalBudget`` and chunk via ``JSONStructuralChunker``.

    :param path: Path to ``task_corpus.json``.

    :return: List of prepared historical budget documents omitting ``client_metadata.name``.
    """
    raw = json.loads(await asyncio.to_thread(path.read_text, encoding="utf-8"))
    budgets = [HistoricalBudget.model_validate(item) for item in raw]
    chunked = await JSONStructuralChunker().chunk(budgets)
    prepared: list[_PreparedDocument] = []
    offset = 0

    for budget in budgets:
        count = len(budget.components)
        # Slice in input order because JSONStructuralChunker emits exactly one chunk per component.
        budget_chunks = chunked.chunks[offset : offset + count]
        offset += count
        doc_metadata = {
            "budget_id": budget.budget_id,
            "client_sector": budget.client_metadata.sector,
            "country": budget.client_metadata.country,
            "main_technology": budget.main_technology,
            "year": budget.year,
            "total_estimated_hours": budget.total_estimated_hours,
            "strategy": "structural",
        }
        prepared.append(
            _PreparedDocument(
                source_path=f"data/samples/{path.name}#{budget.budget_id}",
                document_type="historical_budget",
                doc_metadata=doc_metadata,
                chunks=budget_chunks,
            )
        )
    return prepared


async def _persist_documents(
    documents: list[_PreparedDocument],
    *,
    repository: VectorStoreRepository,
    embedder: OpenAIEmbedder,
) -> tuple[int, int, int]:
    """
    Persist uningested ``documents`` idempotently, skipping existing ``source_path`` rows before embedding.

    :param documents: Prepared multi-family documents ready for embedding and storage.
    :param repository: Active ``VectorStoreRepository``.
    :param embedder: Active ``OpenAIEmbedder`` batching requests by ``embedding_batch_size``.

    :return: Tuple of ``(ingested_documents, skipped_documents, ingested_chunks)``.
    """
    pending: list[_PreparedDocument] = []
    skipped = 0
    # Check existing source_path rows before calling embed_many so reruns incur zero OpenAI embedding cost.
    for doc in documents:
        if await repository.find_document_id(doc.source_path) is not None:
            skipped += 1
        else:
            pending.append(doc)

    if not pending:
        return 0, skipped, 0

    all_texts = [chunk.text for doc in pending for chunk in doc.chunks]
    all_vectors = await embedder.embed_many(all_texts)

    ingested = 0
    ingested_chunks = 0
    offset = 0
    for doc in pending:
        doc_vectors = all_vectors[offset : offset + len(doc.chunks)]
        offset += len(doc.chunks)
        strategy_hint = "structural" if doc.document_type == "historical_budget" else None
        inserts = [
            ChunkInsert(
                chunk_type=derive_chunk_type(chunk, strategy_hint),
                content=chunk.text,
                embedding=vector,
                metadata=build_chunk_metadata(chunk),
            )
            for chunk, vector in zip(doc.chunks, doc_vectors, strict=True)
        ]
        try:
            await repository.persist_document_with_chunks(
                source_path=doc.source_path,
                document_type=doc.document_type,
                doc_metadata=doc.doc_metadata,
                chunks=inserts,
            )
        except DuplicateDocumentError:
            skipped += 1
            continue
        ingested += 1
        ingested_chunks += len(inserts)

    return ingested, skipped, ingested_chunks


async def _run_ingest() -> tuple[int, int, int]:
    """
    Wire PostgreSQL and OpenAI embeddings and ingest all three multi-index fixtures idempotently.

    :return: Tuple of ``(ingested_documents, skipped_documents, ingested_chunks)``.
    :raises RuntimeError: When ``OPENAI_API_KEY`` is missing in ``Settings``.
    """
    settings = Settings()
    if settings.openai_api_key is None or not settings.openai_api_key.get_secret_value().strip():
        raise RuntimeError("OPENAI_API_KEY is not configured in Settings.")

    documents = [
        *prepare_transcript_documents(),
        *prepare_technical_doc_documents(),
        *(await prepare_task_corpus_documents()),
    ]
    pool = await open_pool(settings)
    openai_client = AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value())
    try:
        repository = VectorStoreRepository(pool)
        embedder = OpenAIEmbedder(client=openai_client)
        return await _persist_documents(documents, repository=repository, embedder=embedder)
    finally:
        await openai_client.close()
        await close_pool(pool)


def main() -> int:
    """
    CLI entrypoint for idempotent multi-index sample seeding.

    :return: Exit code ``0`` on success, ``1`` on configuration or runtime failure.
    """
    try:
        # psycopg_pool.AsyncConnectionPool requires SelectorEventLoop on Windows instead of ProactorEventLoop.
        if sys.platform == "win32":
            ingested, skipped, chunks = asyncio.run(_run_ingest(), loop_factory=asyncio.SelectorEventLoop)
        else:
            ingested, skipped, chunks = asyncio.run(_run_ingest())
    except (FileNotFoundError, ValueError, RuntimeError, ConnectionError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    print(f"Multi-index seed complete: {ingested} ingested, {skipped} skipped, {chunks} chunks created.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
