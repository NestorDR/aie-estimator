# scripts/verify_citations_s11.py
"""
Live citation verification CLI for grounded RAG estimates.

Executes ``RagEstimator.estimate_from_transcript_with_details`` end-to-end against
the configured PostgreSQL ``pgvector`` corpus and LLM, prints the resulting
``CitationReport`` (or insufficient-context summary), and optionally persists the
UTF-8 report to ``--output``.
"""

# --- Python Standard Library ---
import argparse
import asyncio
from pathlib import Path
import sys
from typing import Final

# --- Third Party Libraries ---
from openai import AsyncOpenAI

# --- App modules ---
from aie_estimator.foundation.persistence.database import close_pool, open_pool
from aie_estimator.foundation.persistence.repositories.vector_store import VectorStoreRepository
from aie_estimator.generation.rag.embedding.embedder import OpenAIEmbedder
from aie_estimator.generation.rag.estimator import RagEstimator
from aie_estimator.generation.rag.query_reformulator import QueryReformulator
from aie_estimator.generation.rag.reranker import CrossEncoderReranker
from aie_estimator.generation.rag.retriever import SemanticRetriever
from aie_estimator.schemas.rag_estimation import CitationReport, Estimate
from aie_estimator.settings import get_settings

_BACKEND_DIR: Final[Path] = Path(__file__).resolve().parent.parent
_DEFAULT_TRANSCRIPT: Final[Path] = _BACKEND_DIR.parent / "examples" / "transcripts" / "01_clear.txt"


def _format_report(estimate: Estimate, report: CitationReport) -> str:
    """
    Format a ``CitationReport`` summary and per-line audit table for terminal inspection.

    :param estimate: Audited ``Estimate`` instance.
    :param report: Resulting ``CitationReport`` from ``RagEstimator``.

    :return: Multi-line human-readable report string.
    """
    lines = [
        "=== Citation Verification ===",
        f"confidence={estimate.confidence} total_estimated_hours={estimate.total_estimated_hours}",
        (
            f"lines: total={report.total_lines} grounded={report.grounded_lines} "
            f"dangling={report.dangling_lines} insufficient={report.insufficient_lines}"
        ),
        f"verified_citations={report.verified_citations}",
        f"dangling_citations={report.dangling_citations}",
        "",
        f"{'MODULE':<18} {'TASK':<26} {'STATUS':<13} {'CITED':<12} {'MISSING'}",
        "-" * 82,
    ]
    for entry in report.lines:
        lines.append(
            f"{entry.module_name:<18} {entry.task_name:<26} {entry.status:<13} "
            f"{entry.cited_chunk_ids!s:<12} {entry.missing_chunk_ids}"
        )
    return "\n".join(lines)


def _format_insufficient_report(estimate: Estimate) -> str:
    """
    Format a concise summary when estimation short-circuits without a ``CitationReport``.

    :param estimate: Insufficient-context ``Estimate`` returned by the pipeline.

    :return: Multi-line human-readable summary string.
    """
    reason = estimate.insufficient_context_explanation or estimate.reasoning
    return "\n".join(
        [
            "=== Citation Verification ===",
            f"confidence={estimate.confidence} total_estimated_hours={estimate.total_estimated_hours}",
            "citation_report=None (LLM generation skipped; no citations to audit)",
            f"reason={reason}",
        ]
    )


async def _run_live(transcript: str) -> tuple[int, str]:
    """
    Execute ``RagEstimator.estimate_from_transcript_with_details`` and format its ``CitationReport``.

    :param transcript: Raw client transcript text to estimate.

    :return: Tuple of ``(exit_code, formatted_report)``.
    """
    settings = get_settings()
    if settings.openai_api_key is None or not settings.openai_api_key.get_secret_value().strip():
        print("Error: OPENAI_API_KEY is required to run citation verification.", file=sys.stderr)
        return 1, ""

    pool = await open_pool(settings)
    try:
        async with AsyncOpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
            max_retries=0,
        ) as openai_client:
            retriever = SemanticRetriever(
                repository=VectorStoreRepository(pool),
                embedder=OpenAIEmbedder(client=openai_client),
                reranker=CrossEncoderReranker(model_name=settings.reranker_model),
                reranker_enabled=settings.reranker_enabled,
                recall_top_k=settings.retrieval_recall_top_k,
                rrf_k=settings.retrieval_rrf_k,
                iterative_scan=settings.hnsw_iterative_scan,
                ef_search=settings.hnsw_ef_search,
                distance_threshold=settings.retrieval_distance_threshold,
                max_chunks_per_document=settings.retrieval_max_chunks_per_document,
                temporal_decay_enabled=settings.temporal_decay_enabled,
                temporal_decay_half_life_days=settings.temporal_decay_half_life_days,
            )
            reformulator = QueryReformulator(
                model=settings.query_reformulator_model,
                max_tokens=settings.query_reformulator_max_tokens,
            )
            estimator = RagEstimator(
                reformulator=reformulator,
                retriever=retriever,
                model=settings.rag_generation_model,
                max_output_generation_tokens=settings.rag_output_generation_max_tokens,
                max_input_context_tokens=settings.rag_input_context_max_tokens,
                use_u_pattern=settings.rag_context_use_u_pattern,
            )
            result = await estimator.estimate_from_transcript_with_details(transcript)
    finally:
        await close_pool(pool)

    if result.citation_report is None:
        return 0, _format_insufficient_report(result.estimate)
    return 0, _format_report(result.estimate, result.citation_report)


def main(argv: list[str] | None = None) -> int:
    """
    CLI entrypoint for live ``RagEstimator`` line-level citation verification.

    :param argv: Optional CLI argument list (defaults to ``sys.argv[1:]``).

    :return: Exit code ``0`` on success, ``1`` on failure.
    """
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        prog="python scripts/verify_citations_s11.py",
        description="Run RagEstimator against the configured database and LLM and audit line-level citations.",
    )
    parser.add_argument(
        "--transcript",
        type=Path,
        default=_DEFAULT_TRANSCRIPT,
        help=f"Transcript file to estimate (default: {_DEFAULT_TRANSCRIPT}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional UTF-8 file path to save the citation verification report.",
    )
    args = parser.parse_args(argv)

    if not args.transcript.is_file():
        print(f"Error: transcript file not found: {args.transcript}", file=sys.stderr)
        return 1

    transcript = args.transcript.read_text(encoding="utf-8")
    # psycopg async pools cannot run on Windows' default ProactorEventLoop.
    loop_factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None
    exit_code, report_text = asyncio.run(_run_live(transcript), loop_factory=loop_factory)

    if report_text:
        rendered = f"{report_text.rstrip('\n')}\n"
        if args.output is not None and exit_code == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered, encoding="utf-8")
        print(rendered, end="")
    return exit_code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
