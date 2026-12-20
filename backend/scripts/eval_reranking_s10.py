# scripts/eval_reranking_s10.py
"""
In-process A/B/C/D retrieval and cross-encoder reranking benchmark CLI.

Evaluates four retrieval configurations (vector vs. hybrid, with and without
cross-encoder reranking) directly through ``SemanticRetriever`` over PostgreSQL +
``pgvector``. Measures cold reranker load once, discards one warmup run per
``(config, query)`` pair, and reports mean ``Precision@k``, unique-budget
``Recall@k``, and warm-run latency statistics (median, p95, and stage breakdown).
"""

# --- Python Standard Library ---
import argparse
import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Final

# --- Third Party Libraries ---
from openai import AsyncOpenAI

# --- App modules ---
from aie_estimator.foundation.persistence.database import close_pool, open_pool
from aie_estimator.foundation.persistence.repositories.vector_store import VectorStoreRepository
from aie_estimator.generation.rag.analysis.similarity import percentile
from aie_estimator.generation.rag.embedding.embedder import OpenAIEmbedder
from aie_estimator.generation.rag.reranker import CrossEncoderReranker
from aie_estimator.generation.rag.retriever import SemanticRetriever
from aie_estimator.schemas.search import (
    SearchFilters,
    SearchMode,
    SearchResult,
)
from aie_estimator.settings import Settings

_BACKEND_DIR: Final[Path] = Path(__file__).resolve().parent.parent
_DEFAULT_GOLDEN_SET: Final[Path] = _BACKEND_DIR / "data" / "samples" / "golden_retrieval_s10.json"
_DEFAULT_K: Final[int] = 5
_DEFAULT_RUNS: Final[int] = 3
_WARMUP_QUERY: Final[str] = "warmup query"
_WARMUP_DOCUMENT: Final[str] = "warmup document"

BENCHMARK_CONFIGS: Final[tuple[tuple[str, str, SearchMode, bool], ...]] = (
    ("A", "Vector (no rerank)", "vector", False),
    ("B", "Hybrid (no rerank)", "hybrid", False),
    ("C", "Vector + Rerank", "vector", True),
    ("D", "Hybrid + Rerank", "hybrid", True),
)


@dataclass(frozen=True)
class GoldenQuery:
    """One labeled retrieval benchmark query graded by historical ``budget_id``."""

    id: str
    sector: str
    query: str
    relevant_budget_ids: list[str]


def load_golden_set(path: Path) -> list[GoldenQuery]:
    """
    Load and validate the golden retrieval query set from a JSON file.

    :param path: Path to a JSON file containing a non-empty array of query objects.

    :return: Parsed list of ``GoldenQuery`` entries.
    :raises FileNotFoundError: If ``path`` does not exist.
    :raises ValueError: If the JSON structure or any required field is invalid.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Expected a non-empty JSON array of queries in {path}")

    queries: list[GoldenQuery] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Entry {index} in {path} must be a JSON object.")
        query_id = str(item.get("id", "")).strip()
        sector = str(item.get("sector", "")).strip()
        query_text = str(item.get("query", "")).strip()
        relevant_raw = item.get("relevant_budget_ids")
        if not query_id or not sector or not query_text:
            raise ValueError(f"Entry {index} in {path} requires non-empty id, sector, and query.")
        if (
            not isinstance(relevant_raw, list)
            or not relevant_raw
            or not all(isinstance(bid, str) and bid.strip() for bid in relevant_raw)
        ):
            raise ValueError(f"Entry {query_id!r} in {path} requires a non-empty list of relevant_budget_ids.")
        queries.append(
            GoldenQuery(
                id=query_id,
                sector=sector,
                query=query_text,
                relevant_budget_ids=[bid.strip() for bid in relevant_raw],
            )
        )
    return queries


def extract_budget_id(result: SearchResult) -> str | None:
    """
    Extract ``budget_id`` from chunk metadata, falling back to parent document metadata.

    :param result: Ranked ``SearchResult`` returned by ``SemanticRetriever``.

    :return: Non-empty ``budget_id`` string, or ``None`` if absent.
    """
    budget_id = result.metadata.get("budget_id") or result.document_metadata.get("budget_id")
    return str(budget_id) if budget_id else None


def grade_results(
    results: list[SearchResult],
    relevant_budget_ids: list[str],
    k: int,
) -> tuple[float, float, list[str]]:
    """
    Grade retrieved chunks against expected ``budget_id`` labels.

    ``Precision@k`` divides relevant returned chunks by ``k`` (``0.0`` when ``k == 0``),
    so queries returning fewer than ``k`` chunks are not inflated.
    ``Recall@k`` divides the count of unique relevant budgets matched by the total
    number of expected relevant budgets.

    :param results: Top-k ``SearchResult`` items returned for one query.
    :param relevant_budget_ids: Ground-truth ``budget_id`` values for the query.
    :param k: Requested top-k ceiling.

    :return: Tuple of ``(precision_at_k, recall_at_k, retrieved_budget_ids)``.
    """
    retrieved_budget_ids = [extract_budget_id(result) or "unknown" for result in results]
    relevant_set = set(relevant_budget_ids)
    relevant_hits = sum(1 for bid in retrieved_budget_ids if bid in relevant_set)
    precision_at_k = (relevant_hits / k) if k > 0 else 0.0
    matched_unique = {bid for bid in retrieved_budget_ids if bid in relevant_set}
    recall_at_k = (len(matched_unique) / len(relevant_set)) if relevant_set else 0.0
    return precision_at_k, recall_at_k, retrieved_budget_ids


async def run_benchmark(
    retriever: Any,
    golden_queries: list[GoldenQuery],
    *,
    k: int = _DEFAULT_K,
    runs: int = _DEFAULT_RUNS,
    distance_threshold: float | None = None,
    max_chunks_per_document: int | None = None,
    cold_reranker_load_ms: float = 0.0,
    reranker_model: str = "",
    effective_distance_threshold: float | None = None,
    effective_max_chunks_per_document: int | None = None,
) -> dict[str, Any]:
    """
    Execute the 4-configuration A/B/C/D benchmark over ``golden_queries``.

    Per ``(config, query)`` pair, runs 1 discarded warmup search followed by ``runs``
    measured searches using ``time.perf_counter()`` for end-to-end warm latency.

    :param retriever: Active ``SemanticRetriever`` (or offline test double).
    :param golden_queries: Labeled benchmark queries.
    :param k: Requested top-k chunks per query.
    :param runs: Number of measured warm runs per ``(config, query)`` pair.
    :param distance_threshold: Optional cosine-distance cutoff override.
    :param max_chunks_per_document: Optional per-document chunk cap override.
    :param cold_reranker_load_ms: Pre-measured one-time cross-encoder load duration in ms.
    :param reranker_model: Identifier of the configured cross-encoder model.
    :param effective_distance_threshold: Active threshold recorded in report metadata.
    :param effective_max_chunks_per_document: Active per-document cap recorded in report metadata.

    :return: Structured benchmark report dictionary ready for JSON or Markdown rendering.
    """
    budget_filters = SearchFilters(document_types=["historical_budget"])
    config_reports: list[dict[str, Any]] = []

    for code, label, mode, rerank in BENCHMARK_CONFIGS:
        query_reports: list[dict[str, Any]] = []
        all_latencies_ms: list[float] = []
        all_embed_ms: list[float] = []
        all_db_ms: list[float] = []
        all_rerank_ms: list[float] = []
        queries_below_k: list[str] = []

        for gq in golden_queries:
            # Discard one warmup run per (config, query) to stabilize DB/page-cache and connection latency.
            await retriever.search(
                query=gq.query,
                k=k,
                mode=mode,
                filters=budget_filters,
                distance_threshold=distance_threshold,
                max_chunks_per_document=max_chunks_per_document,
                rerank=rerank,
            )

            query_latencies_ms: list[float] = []
            graded_results: list[SearchResult] = []
            for run_index in range(runs):
                started_at = time.perf_counter()
                response = await retriever.search(
                    query=gq.query,
                    k=k,
                    mode=mode,
                    filters=budget_filters,
                    distance_threshold=distance_threshold,
                    max_chunks_per_document=max_chunks_per_document,
                    rerank=rerank,
                )
                elapsed_ms = (time.perf_counter() - started_at) * 1000.0
                query_latencies_ms.append(elapsed_ms)
                all_latencies_ms.append(elapsed_ms)
                all_embed_ms.append(float(response.embedding_time_ms))
                all_db_ms.append(float(response.db_time_ms))
                all_rerank_ms.append(float(response.rerank_time_ms))
                if run_index == 0:
                    graded_results = response.results

            precision_at_k, recall_at_k, retrieved_budget_ids = grade_results(
                graded_results,
                gq.relevant_budget_ids,
                k,
            )
            result_count = len(graded_results)
            if result_count < k:
                queries_below_k.append(gq.id)

            query_reports.append(
                {
                    "id": gq.id,
                    "sector": gq.sector,
                    "query": gq.query,
                    "relevant_budget_ids": gq.relevant_budget_ids,
                    "retrieved_budget_ids": retrieved_budget_ids,
                    "result_count": result_count,
                    "precision_at_k": round(precision_at_k, 4),
                    "recall_at_k": round(recall_at_k, 4),
                    "median_latency_ms": round(statistics.median(query_latencies_ms), 2),
                }
            )

        mean_precision = statistics.fmean(entry["precision_at_k"] for entry in query_reports)
        mean_recall = statistics.fmean(entry["recall_at_k"] for entry in query_reports)
        config_reports.append(
            {
                "config": code,
                "label": label,
                "mode": mode,
                "rerank": rerank,
                "mean_precision_at_k": round(mean_precision, 4),
                "mean_recall_at_k": round(mean_recall, 4),
                "median_latency_ms": round(statistics.median(all_latencies_ms), 2),
                "p95_latency_ms": round(percentile(all_latencies_ms, 95.0), 2),
                "median_embedding_ms": round(statistics.median(all_embed_ms), 2),
                "median_db_ms": round(statistics.median(all_db_ms), 2),
                "median_rerank_ms": round(statistics.median(all_rerank_ms), 2),
                "queries_below_k": queries_below_k,
                "queries": query_reports,
            }
        )

    return {
        "metadata": {
            "k": k,
            "runs_per_query": runs,
            "query_count": len(golden_queries),
            "reranker_model": reranker_model,
            "cold_reranker_load_ms": round(cold_reranker_load_ms, 2),
            "distance_threshold": effective_distance_threshold,
            "max_chunks_per_document": effective_max_chunks_per_document,
        },
        "configs": config_reports,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """
    Format a benchmark report dictionary into readable Markdown tables.

    :param report: Report dictionary returned by ``run_benchmark``.

    :return: Multi-section Markdown string with setup metadata, A/B/C/D summary, and per-query detail.
    """
    meta = report["metadata"]
    k = meta["k"]
    lines = [
        "# Retrieval & Reranking Benchmark (A/B/C/D)",
        "",
        "## Setup",
        f"- Queries: {meta['query_count']} | Top-k: {k} | Measured runs/query: {meta['runs_per_query']} (+1 warmup)",
        f"- Reranker model: `{meta['reranker_model']}` | Cold load: {meta['cold_reranker_load_ms']:.2f} ms",
        f"- Distance threshold: {meta['distance_threshold']} | Max chunks/document: {meta['max_chunks_per_document']}",
        "",
        "## A/B/C/D Summary",
        "",
        f"| Config | Mode | Rerank | Mean P@{k} | Mean R@{k} | Median Latency (ms) | p95 Latency (ms) | Median Embed (ms) | Median DB (ms) | Median Rerank (ms) | Queries < k |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for cfg in report["configs"]:
        below_k = ", ".join(cfg["queries_below_k"]) if cfg["queries_below_k"] else "none"
        lines.append(
            f"| {cfg['config']} ({cfg['label']}) | `{cfg['mode']}` | `{cfg['rerank']}` "
            f"| {cfg['mean_precision_at_k']:.4f} | {cfg['mean_recall_at_k']:.4f} "
            f"| {cfg['median_latency_ms']:.2f} | {cfg['p95_latency_ms']:.2f} "
            f"| {cfg['median_embedding_ms']:.2f} | {cfg['median_db_ms']:.2f} "
            f"| {cfg['median_rerank_ms']:.2f} | {below_k} |"
        )

    lines.extend(["", "## Per-Query Breakdown", ""])
    for cfg in report["configs"]:
        lines.extend(
            [
                f"### Config {cfg['config']}: {cfg['label']}",
                "",
                f"| Query | Sector | Returned | P@{k} | R@{k} | Median (ms) | Retrieved Budgets |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
            ]
        )
        for q in cfg["queries"]:
            budgets = ", ".join(q["retrieved_budget_ids"]) if q["retrieved_budget_ids"] else "(none)"
            lines.append(
                f"| {q['id']} | {q['sector']} | {q['result_count']}/{k} "
                f"| {q['precision_at_k']:.4f} | {q['recall_at_k']:.4f} "
                f"| {q['median_latency_ms']:.2f} | {budgets} |"
            )
        lines.append("")

    return "\n".join(lines)


async def _execute_live_benchmark(
    args: argparse.Namespace,
    golden_queries: list[GoldenQuery],
) -> dict[str, Any]:
    """
    Wire live PostgreSQL, OpenAI embeddings, and local cross-encoder reranker and run the benchmark.

    :param args: Parsed CLI arguments.
    :param golden_queries: Validated golden queries to evaluate.

    :return: Structured benchmark report dictionary.
    :raises RuntimeError: If ``OPENAI_API_KEY`` is missing.
    :raises ConnectionError: If PostgreSQL is unconfigured or unreachable.
    """
    settings = Settings()
    if settings.openai_api_key is None or not settings.openai_api_key.get_secret_value().strip():
        raise RuntimeError("OPENAI_API_KEY is not configured in Settings.")

    reranker = CrossEncoderReranker(model_name=settings.reranker_model)
    # Trigger and time the one-time lazy model load before any timed benchmark queries execute.
    load_started = time.perf_counter()
    reranker.score(_WARMUP_QUERY, [_WARMUP_DOCUMENT])
    cold_reranker_load_ms = (time.perf_counter() - load_started) * 1000.0

    pool = await open_pool(settings)
    openai_client = AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value())
    try:
        retriever = SemanticRetriever(
            repository=VectorStoreRepository(pool),
            embedder=OpenAIEmbedder(client=openai_client),
            reranker=reranker,
            reranker_enabled=False,
            recall_top_k=settings.retrieval_recall_top_k,
            rrf_k=settings.retrieval_rrf_k,
            iterative_scan=settings.hnsw_iterative_scan,
            ef_search=settings.hnsw_ef_search,
            distance_threshold=settings.retrieval_distance_threshold,
            max_chunks_per_document=settings.retrieval_max_chunks_per_document,
        )
        effective_threshold = (
            settings.retrieval_distance_threshold if args.distance_threshold is None else args.distance_threshold
        )
        effective_cap = (
            settings.retrieval_max_chunks_per_document
            if args.max_chunks_per_document is None
            else args.max_chunks_per_document
        )
        return await run_benchmark(
            retriever,
            golden_queries,
            k=args.k,
            runs=args.runs,
            distance_threshold=args.distance_threshold,
            max_chunks_per_document=args.max_chunks_per_document,
            cold_reranker_load_ms=cold_reranker_load_ms,
            reranker_model=settings.reranker_model,
            effective_distance_threshold=effective_threshold,
            effective_max_chunks_per_document=effective_cap,
        )
    finally:
        await openai_client.close()
        await close_pool(pool)


def _build_parser() -> argparse.ArgumentParser:
    """
    Build the CLI argument parser for the A/B/C/D reranking benchmark.

    :return: Configured ``argparse.ArgumentParser`` instance.
    """
    parser = argparse.ArgumentParser(
        prog="python scripts/eval_reranking_s10.py",
        description="Benchmark vector vs. hybrid retrieval with and without cross-encoder reranking.",
    )
    parser.add_argument(
        "--golden-set",
        type=Path,
        default=_DEFAULT_GOLDEN_SET,
        help=f"Path to golden retrieval JSON file (default: {_DEFAULT_GOLDEN_SET}).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=_DEFAULT_RUNS,
        help=f"Measured warm runs per (config, query) pair (default: {_DEFAULT_RUNS}).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=_DEFAULT_K,
        help=f"Top-k results per query (default: {_DEFAULT_K}).",
    )
    parser.add_argument(
        "--distance-threshold",
        type=float,
        default=None,
        help="Optional cosine-distance cutoff override (default: inherits Settings.retrieval_distance_threshold).",
    )
    parser.add_argument(
        "--max-chunks-per-document",
        type=int,
        default=None,
        help="Optional per-document chunk cap override (default: inherits Settings.retrieval_max_chunks_per_document).",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=None,
        help="Optional UTF-8 file path to write the rendered Markdown report.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional UTF-8 file path to write the raw JSON benchmark report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """
    CLI entrypoint executing the 4-configuration retrieval and reranking benchmark.

    :param argv: Optional CLI argument list (defaults to ``sys.argv[1:]``).

    :return: Exit code ``0`` on success, ``1`` on validation, file, or runtime error.
    """
    args = _build_parser().parse_args(argv)
    if args.k < 1:
        print(f"Error: --k must be >= 1 (got {args.k}).", file=sys.stderr)
        return 1
    if args.runs < 1:
        print(f"Error: --runs must be >= 1 (got {args.runs}).", file=sys.stderr)
        return 1
    if args.distance_threshold is not None and not (0.0 <= args.distance_threshold <= 2.0):
        print(
            f"Error: --distance-threshold must be between 0.0 and 2.0 (got {args.distance_threshold}).",
            file=sys.stderr,
        )
        return 1
    if args.max_chunks_per_document is not None and args.max_chunks_per_document < 1:
        print(
            f"Error: --max-chunks-per-document must be >= 1 (got {args.max_chunks_per_document}).",
            file=sys.stderr,
        )
        return 1

    try:
        golden_queries = load_golden_set(args.golden_set)
        # psycopg_pool.AsyncConnectionPool requires SelectorEventLoop on Windows instead of ProactorEventLoop.
        if sys.platform == "win32":
            report = asyncio.run(_execute_live_benchmark(args, golden_queries), loop_factory=asyncio.SelectorEventLoop)
        else:
            report = asyncio.run(_execute_live_benchmark(args, golden_queries))
    except (FileNotFoundError, ValueError, RuntimeError, ConnectionError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    markdown = render_markdown(report)
    if args.output_markdown is not None:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(markdown, encoding="utf-8")
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(markdown, end="")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
