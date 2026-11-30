# scripts/compare_chunkers.py
"""
Standalone async CLI comparing RAG budget chunking strategies and transcript segmentation.

Supports ``--json [PATH]`` for ``HistoricalBudget`` corpora and ``--plain-text [PATH]``
for ``TopicSegmentationChunker`` threshold calibration, printing compact tables to
``stdout`` and optionally writing a Markdown baseline report via ``--output``.
"""

# --- Python Standard Library ---
import argparse
import asyncio
from contextlib import redirect_stdout
from datetime import date
import json
from pathlib import Path
import sys
from typing import Final

# --- App modules ---
from aie_estimator.dependencies import (
    get_anthropic_client,
    get_chunker_registry,
    get_embedder,
    get_openai_client,
    get_settings,
)
from aie_estimator.schemas.embeddings import (
    ChunkingStrategy,
    HistoricalBudget,
    TranscriptDocument,
    TranscriptMetadata,
)
from aie_estimator.generation.rag.analysis.comparison import (
    DEFAULT_COMPARISON_QUERIES,
    DEFAULT_TRANSCRIPT_THRESHOLDS,
    ChunkingComparator,
    ChunkingStats,
    QueryResult,
    TranscriptThresholdResult,
    evaluate_transcript_segmentation,
)
from aie_estimator.generation.rag.chunking.helpers import serialize_budget
from aie_estimator.generation.rag.chunking.protocol import Chunker
from aie_estimator.generation.rag.embedding.embedder import OpenAIEmbedder

_BACKEND_DIR: Final[Path] = Path(__file__).resolve().parent.parent
_DEFAULT_BUDGETS_PATH: Final[Path] = _BACKEND_DIR / "data" / "samples" / "budgets_sample.json"
_DEFAULT_TRANSCRIPT_PATH: Final[Path] = _BACKEND_DIR / "data" / "samples" / "transcript_sample.txt"


def _load_budgets(path: Path) -> list[HistoricalBudget]:
    """Load and validate ``HistoricalBudget`` records from a JSON array file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [HistoricalBudget.model_validate(item) for item in raw]


def _load_transcript(path: Path) -> TranscriptDocument:
    """Load a plain-text transcript file into a validated ``TranscriptDocument``."""
    return TranscriptDocument(
        meeting_id=path.stem.upper(),
        raw_text=path.read_text(encoding="utf-8"),
        metadata=TranscriptMetadata(meeting_date=date.today().isoformat(), phase="discovery"),
    )


def _resolve_queries(raw_queries: str, show_top_k: int, output_path: Path | None) -> list[str]:
    """Resolve evaluation queries from CLI flags, defaulting to curated queries when requested."""
    stripped = raw_queries.strip()
    # Auto-enable curated queries when retrieval output or a full Markdown report is requested without --queries.
    if stripped == "default" or (not stripped and (show_top_k > 0 or output_path is not None)):
        return list(DEFAULT_COMPARISON_QUERIES)
    if not stripped:
        return []
    return [query.strip() for query in stripped.split(",") if query.strip()]


def _parse_thresholds(raw_thresholds: str) -> tuple[float, ...]:
    """Parse comma-separated float thresholds or return ``DEFAULT_TRANSCRIPT_THRESHOLDS``."""
    if not raw_thresholds.strip():
        return DEFAULT_TRANSCRIPT_THRESHOLDS
    return tuple(float(item.strip()) for item in raw_thresholds.split(",") if item.strip())


def _metric_headers(*, markdown: bool, calls_label: tuple[str, str], cost_label: tuple[str, str]) -> list[str]:
    """Build shared trailing metric column headers for budget and transcript tables."""
    return [
        "Min" if markdown else "min",
        "P50" if markdown else "p50",
        "P95" if markdown else "p95",
        "Max" if markdown else "max",
        "Orphans (<20)" if markdown else "orphans",
        "Obese (>800)" if markdown else "obese",
        calls_label[0] if markdown else calls_label[1],
        cost_label[0] if markdown else cost_label[1],
        "Latency (ms)" if markdown else "ms",
    ]


def _metric_cells(item: ChunkingStats | TranscriptThresholdResult, cost_usd: float) -> list[str]:
    """Format shared trailing metric cells for budget and transcript rows."""
    td = item.token_distribution
    return [
        str(td.min),
        str(td.p50),
        str(td.p95),
        str(td.max),
        str(item.n_orphan_chunks),
        str(item.n_obese_chunks),
        str(item.extra_api_calls),
        f"{cost_usd:.6f}",
        f"{item.latency_ms:.1f}",
    ]


def _budget_table_rows(stats: dict[str, ChunkingStats], *, markdown: bool = False) -> tuple[list[str], list[list[str]]]:
    """Build headers and string cells shared by terminal and Markdown budget tables."""
    headers = [
        "Strategy" if markdown else "strategy",
        "Chunks" if markdown else "n_chunks",
        *_metric_headers(
            markdown=markdown,
            calls_label=("Extra Calls", "extra_calls"),
            cost_label=("Total USD", "total_usd"),
        ),
    ]
    rows = [
        [f"`{name}`" if markdown else name, str(stat.n_chunks), *_metric_cells(stat, stat.total_cost_usd)]
        for name, stat in stats.items()
    ]
    return headers, rows


def _transcript_table_rows(
    results: list[TranscriptThresholdResult],
    *,
    markdown: bool = False,
) -> tuple[list[str], list[list[str]]]:
    """Build headers and string cells shared by terminal and Markdown transcript tables."""
    headers = [
        "Threshold" if markdown else "threshold",
        "Chunks" if markdown else "n_chunks",
        *_metric_headers(
            markdown=markdown,
            calls_label=("API Calls", "api_calls"),
            cost_label=("Cost USD", "cost_usd"),
        ),
    ]
    rows = [
        [f"{item.threshold:.2f}", str(item.n_chunks), *_metric_cells(item, item.extra_cost_usd)]
        for item in results
    ]
    return headers, rows


def _format_table(headers: list[str], rows: list[list[str]]) -> str:
    """Format an aligned plain-text table for terminal output."""
    widths = [len(header) for header in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))
    header_line = "  ".join(header.ljust(widths[idx]) for idx, header in enumerate(headers))
    sep_line = "  ".join("-" * widths[idx] for idx in range(len(headers)))
    body_lines = ["  ".join(cell.ljust(widths[idx]) for idx, cell in enumerate(row)) for row in rows]
    return "\n".join([header_line, sep_line, *body_lines])


def _format_markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    """Format a GitHub-Flavored Markdown pipe table."""
    align = [" :--- ", *([":---:"] * (len(headers) - 1))]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(align) + "|",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def _print_budget_results(
    stats: dict[str, ChunkingStats],
    skipped: dict[str, str],
    queries: dict[str, list[QueryResult]],
    budgets: list[HistoricalBudget],
    *,
    show_stats: bool,
    show_top_k: int,
    resolve_parents: bool,
) -> None:
    """Print budget corpus health stats, skipped notices, and top-k matches to ``stdout``."""
    if show_stats or not queries:
        headers, rows = _budget_table_rows(stats)
        if rows:
            print(_format_table(headers, rows))
        for skipped_name, reason in skipped.items():
            print(f"[skipped] {skipped_name}: {reason}")

    if queries and (show_top_k > 0 or not show_stats):
        parents = {f"{b.budget_id}::parent": serialize_budget(b) for b in budgets} if resolve_parents else {}
        for strategy, query_results in queries.items():
            print(f"\n=== {strategy} ===")
            for qr in query_results:
                print(f"\nQuery: {qr.query}")
                for rank, match in enumerate(qr.top_k, start=1):
                    print(f"  {rank}. [{match.cosine:.4f}] {match.chunk_id}")
                    print(f"     {match.text_preview}")
                    if resolve_parents and "::" in match.chunk_id:
                        parent_id = f"{match.chunk_id.split('::', maxsplit=1)[0]}::parent"
                        # Skip parent expansion when the matched chunk itself is already the ::parent record.
                        if parent_id in parents and parent_id != match.chunk_id:
                            preview = " ".join(parents[parent_id].split())[:120]
                            print(f"     -> parent {parent_id}: {preview}...")


def _render_markdown_report(
    stats: dict[str, ChunkingStats] | None,
    skipped: dict[str, str],
    queries: dict[str, list[QueryResult]],
    transcript_results: list[TranscriptThresholdResult] | None,
) -> str:
    """Render an English Markdown comparison report for ``--output``."""
    lines = ["# Chunking Strategy Comparison", ""]
    if stats is not None:
        headers, rows = _budget_table_rows(stats, markdown=True)
        lines.extend(["## Budget Corpus Health", "", *_format_markdown_table(headers, rows)])
        if skipped:
            lines.extend(["", "### Skipped Strategies", ""])
            for name, reason in skipped.items():
                lines.append(f"- `{name}`: {reason}")
        if queries:
            lines.extend(["", "## Top-k Retrieval Signals", ""])
            sample_queries = [qr.query for qr in next(iter(queries.values()))]
            for query in sample_queries:
                lines.extend([f"### {query}", ""])
                for name, query_results in queries.items():
                    match = next((qr for qr in query_results if qr.query == query), None)
                    if match is None:
                        continue
                    summary = ", ".join(f"`{top.chunk_id}` ({top.cosine:.4f})" for top in match.top_k)
                    lines.append(f"- **{name}**: {summary}")
                lines.append("")

    if transcript_results:
        headers, rows = _transcript_table_rows(transcript_results, markdown=True)
        lines.extend(["## Transcript Topic Segmentation", "", *_format_markdown_table(headers, rows), ""])

    return "\n".join(lines).rstrip() + "\n"


async def _run_comparison(
    *,
    budgets: list[HistoricalBudget] | None,
    selected_registry: dict[ChunkingStrategy, Chunker | None],
    queries: list[str],
    top_k: int,
    transcript: TranscriptDocument | None,
    thresholds: tuple[float, ...],
    embedder: OpenAIEmbedder | None,
    embedding_model: str,
) -> tuple[
    dict[str, ChunkingStats] | None,
    dict[str, str],
    dict[str, list[QueryResult]],
    list[TranscriptThresholdResult] | None,
]:
    """Execute requested budget and/or transcript comparisons asynchronously."""
    stats: dict[str, ChunkingStats] | None = None
    skipped: dict[str, str] = {}
    query_results: dict[str, list[QueryResult]] = {}

    if budgets is not None:
        comparator = ChunkingComparator(
            chunkers=selected_registry,
            embedder=embedder,
            embedding_model=embedding_model,
        )
        stats, skipped = await comparator.compute_stats(budgets)
        query_results = await comparator.run_queries(budgets, queries, top_k=top_k)

    transcript_results: list[TranscriptThresholdResult] | None = None
    if transcript is not None and embedder is not None:
        transcript_results = await evaluate_transcript_segmentation([transcript], embedder, thresholds=thresholds)

    return stats, skipped, query_results, transcript_results


def _build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``compare_chunkers.py``."""
    parser = argparse.ArgumentParser(
        prog="python scripts/compare_chunkers.py",
        description="Compare RAG budget chunking strategies and transcript topic segmentation.",
    )
    parser.add_argument(
        "--json",
        nargs="?",
        const=_DEFAULT_BUDGETS_PATH,
        default=None,
        type=Path,
        help="Evaluate HistoricalBudget strategies on a JSON file (defaults to data/samples/budgets_sample.json).",
    )
    parser.add_argument(
        "--plain-text",
        nargs="?",
        const=_DEFAULT_TRANSCRIPT_PATH,
        default=None,
        type=Path,
        help="Evaluate TopicSegmentationChunker on a plain-text transcript (defaults to data/samples/transcript_sample.txt).",
    )
    parser.add_argument("--strategies", default="all", help="'all' or comma-separated budget strategy names.")
    parser.add_argument("--queries", default="", help="'default', comma-separated queries, or empty.")
    parser.add_argument("--show-stats", action="store_true", help="Print corpus health statistics table.")
    parser.add_argument("--show-top-k", type=int, default=0, metavar="N", help="Print top-N matches per query.")
    parser.add_argument("--resolve-parents", action="store_true", help="Print parent preview for hierarchical child matches.")
    parser.add_argument(
        "--transcript-thresholds",
        default="",
        help="Comma-separated similarity thresholds for --plain-text (defaults to 0.45,0.55,0.65).",
    )
    parser.add_argument("--output", type=Path, default=None, help="Write a Markdown comparison report to this path.")
    return parser


def _select_strategies(
    raw_strategies: str,
    registry: dict[ChunkingStrategy, Chunker | None],
) -> dict[ChunkingStrategy, Chunker | None]:
    """Resolve requested strategy names from ``registry``, failing fast on unknown or unavailable names."""
    if raw_strategies.strip() == "all":
        return dict(registry)
    selected: dict[ChunkingStrategy, Chunker | None] = {}
    for name in (item.strip() for item in raw_strategies.split(",") if item.strip()):
        if name not in registry:
            raise ValueError(f"Unknown strategy '{name}'. Available: {', '.join(registry)}.")
        chunker = registry[name]  # type: ignore[index]
        if chunker is None:
            raise ValueError(f"Strategy '{name}' is unavailable (missing provider credentials).")
        selected[name] = chunker  # type: ignore[index]
    return selected


def main(argv: list[str] | None = None) -> int:
    """
    CLI entrypoint for comparing RAG chunking strategies offline or against live APIs.

    :param argv: Optional CLI argument list (defaults to ``sys.argv[1:]``).

    :return: Exit code ``0`` on success, ``1`` on missing credentials or invalid arguments.
    """
    args = _build_parser().parse_args(argv)
    if args.json is None and args.plain_text is None:
        args.json = _DEFAULT_BUDGETS_PATH

    # Route early structlog bootstrap lines emitted during Settings/client load to stderr.
    with redirect_stdout(sys.stderr):
        settings = get_settings()
        openai_client = get_openai_client()
        embedder = get_embedder(openai_client)
        anthropic_client = get_anthropic_client()
        registry = get_chunker_registry(
            embedder=embedder,
            anthropic_client=anthropic_client,
            settings=settings,
        )

    selected_registry: dict[ChunkingStrategy, Chunker | None] = {}
    budgets: list[HistoricalBudget] | None = None
    queries: list[str] = []

    if args.json is not None:
        try:
            selected_registry = _select_strategies(args.strategies, registry)
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        budgets = _load_budgets(args.json)
        queries = _resolve_queries(args.queries, args.show_top_k, args.output)
        if queries and embedder is None:
            print("Error: OPENAI_API_KEY is required for retrieval queries.", file=sys.stderr)
            return 1

    transcript = _load_transcript(args.plain_text) if args.plain_text is not None else None
    if transcript is not None and embedder is None:
        print("Error: OPENAI_API_KEY is required for --plain-text transcript evaluation.", file=sys.stderr)
        return 1

    thresholds = _parse_thresholds(args.transcript_thresholds)
    # SelectorEventLoop avoids ProactorEventLoop socket/transport teardown issues on Windows CLI exit.
    loop_factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None
    try:
        stats, skipped, query_results, transcript_results = asyncio.run(
            _run_comparison(
                budgets=budgets,
                selected_registry=selected_registry,
                queries=queries,
                top_k=args.show_top_k or 3,
                transcript=transcript,
                thresholds=thresholds,
                embedder=embedder,
                embedding_model=settings.embedding_model,
            ),
            loop_factory=loop_factory,
        )
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if stats is not None and budgets is not None:
        _print_budget_results(
            stats,
            skipped,
            query_results,
            budgets,
            show_stats=args.show_stats,
            show_top_k=args.show_top_k,
            resolve_parents=args.resolve_parents,
        )

    if transcript_results is not None:
        headers, rows = _transcript_table_rows(transcript_results)
        print("\nTranscript Topic Segmentation:")
        print(_format_table(headers, rows))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            _render_markdown_report(stats, skipped, query_results, transcript_results),
            encoding="utf-8",
        )
        print(f"\nReport written to {args.output}")

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
