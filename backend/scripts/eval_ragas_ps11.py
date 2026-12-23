# scripts/eval_ragas_ps11.py
"""
Standalone 4-metric RAGAS evaluation CLI for the grounded RAG estimation pipeline.

Loads the curated hours-based golden generation dataset (``Q1``-``Q5``), executes
``RagEstimator.estimate_from_transcript_with_details(..., mode="hybrid")`` with
configured retrieval defaults, renders each structured ``Estimate`` into hours-based
plain text, and scores ``faithfulness``, ``answer_relevancy``, ``context_precision``,
and ``context_recall`` using ``ragas 0.4.4`` scorers routed through ``llm_profiles.yml``.
"""

# --- Python Standard Library ---
import argparse
import asyncio
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Final, TypeVar

# --- Third Party Libraries ---
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

# --- App modules ---
from aie_estimator.foundation.llm import GenerationOptions, call_llm
from aie_estimator.foundation.persistence.database import close_pool, open_pool
from aie_estimator.foundation.persistence.repositories.vector_store import VectorStoreRepository
from aie_estimator.generation.rag.embedding.embedder import OpenAIEmbedder
from aie_estimator.generation.rag.estimator import RagEstimator
from aie_estimator.generation.rag.query_reformulator import QueryReformulator
from aie_estimator.generation.rag.reranker import CrossEncoderReranker
from aie_estimator.generation.rag.retriever import SemanticRetriever
from aie_estimator.schemas.rag_estimation import Estimate
from aie_estimator.schemas.search import DEFAULT_SEARCH_K
from aie_estimator.settings import Settings, get_settings
from aie_estimator.utils.constants import DEFAULT_FAST_PROFILE

_BACKEND_DIR: Final[Path] = Path(__file__).resolve().parent.parent
_DEFAULT_GOLDEN_PATH: Final[Path] = _BACKEND_DIR / "data" / "samples" / "golden_generation_ps11.json"
_DEFAULT_OUTPUT_PATH: Final[Path] = _BACKEND_DIR / "evals" / "ragas_baseline_ps11.json"
_DEFAULT_JUDGE_MODEL: Final[str] = DEFAULT_FAST_PROFILE
_ResponseT = TypeVar("_ResponseT", bound=BaseModel)

METRIC_KEYS: Final[tuple[str, ...]] = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)


class GoldenGenerationEntry(BaseModel):
    """One labeled generation evaluation query with its hours-based reference answer."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    id: str = Field(min_length=1)
    sector: str = Field(min_length=1)
    query: str = Field(min_length=1)
    relevant_budget_ids: list[str] = Field(default_factory=list)
    ground_truth: str = Field(min_length=1)


def load_golden_generation_set(path: Path) -> list[GoldenGenerationEntry]:
    """
    Load and validate the curated golden generation dataset from ``path``.

    :param path: Path to the JSON file containing a non-empty array of golden query objects.

    :return: Validated list of ``GoldenGenerationEntry`` records.
    :raises FileNotFoundError: If ``path`` does not exist.
    :raises ValueError: If the JSON payload is empty or fails schema validation.
    """
    entries = TypeAdapter(list[GoldenGenerationEntry]).validate_json(path.read_text(encoding="utf-8"))
    if not entries:
        raise ValueError(f"Expected a non-empty JSON array in {path}.")
    return entries


def render_estimate_text(estimate: Estimate) -> str:
    """
    Render a structured ``Estimate`` into clean, hours-based plain text for RAGAS scoring.

    Omits analysis-only metadata labels (confidence, impact tags, and grounding badges) so
    RAGAS scores the estimation content rather than internal evaluation tags.

    :param estimate: Validated ``Estimate`` returned by ``RagEstimator``.

    :return: Multi-line plain-text representation of the estimate.
    """
    if estimate.confidence == "insufficient":
        explanation = estimate.insufficient_context_explanation or estimate.reasoning
        return "\n".join(
            [
                "Insufficient context to produce a grounded estimate.",
                f"Explanation: {explanation}",
                f"Reasoning: {estimate.reasoning}",
            ]
        )

    lines = [
        f"Total estimated hours: {estimate.total_estimated_hours}h",
        f"Duration: {estimate.duration_weeks} weeks",
    ]
    for module in estimate.modules:
        lines.append(f"Module: {module.name}")
        for task in module.tasks:
            # TaskItem._validate_grounding_integrity guarantees non-null estimated_hours iff grounded=True.
            if task.estimated_hours is not None:
                lines.append(f"  - {task.name}: {task.estimated_hours}h")
            else:
                lines.append(f"  - {task.name}: insufficient historical data")

    if estimate.assumptions:
        lines.append("Assumptions:")
        for assumption in estimate.assumptions:
            lines.append(f"  - {assumption.description} ({assumption.rationale})")

    lines.append(f"Reasoning: {estimate.reasoning}")
    return "\n".join(lines)


def _extract_finite_score(metric_result: Any) -> float | None:
    """
    Extract a finite rounded float from a RAGAS ``MetricResult`` (converting ``NaN``/``Inf`` to ``None``).

    :param metric_result: Object exposing a ``.value`` attribute or numeric score.

    :return: Score rounded to 4 decimal places, or ``None`` when non-finite.
    """
    raw_value = metric_result.value if hasattr(metric_result, "value") else metric_result
    if raw_value is None:
        return None
    numeric = float(raw_value)
    if not math.isfinite(numeric):
        return None
    return round(numeric, 4)


class _ProfileRagasLLM(InstructorBaseRagasLLM):
    """RAGAS LLM adapter routing judge calls through ``call_llm`` and ``llm_profiles.yml``."""

    def __init__(self, model: str) -> None:
        """
        Store the logical profile or model identifier used for RAGAS judge calls.

        :param model: Profile name from ``llm_profiles.yml`` (e.g. ``reasoner-fast``) or model ID.
        """
        self.model: Final[str] = model

    def generate(self, prompt: str, response_model: type[_ResponseT]) -> _ResponseT:
        """
        Reject synchronous RAGAS calls because ``call_llm`` is async-only.

        :param prompt: Rendered RAGAS judge prompt.
        :param response_model: Expected Pydantic response schema.

        :return: Never returns; always raises ``NotImplementedError``.
        :raises NotImplementedError: Always, because callers must use ``ascore`` / ``agenerate``.
        """
        raise NotImplementedError("Use async RAGAS scoring (ascore) with _ProfileRagasLLM.")

    async def agenerate(self, prompt: str, response_model: type[_ResponseT]) -> _ResponseT:
        """
        Execute an async structured RAGAS judge call via ``call_llm``.

        :param prompt: Rendered RAGAS judge prompt.
        :param response_model: Target Pydantic schema requested by RAGAS.

        :return: Validated Pydantic instance returned by ``call_llm``.
        """
        response = await call_llm(
            user_prompt=prompt,
            system_prompt=None,
            opts=GenerationOptions(model=self.model),
            response_model=response_model,
        )
        return response["result"]


def build_ragas_scorers(
    openai_client: AsyncOpenAI,
    *,
    judge_model: str,
    embedding_model: str,
) -> dict[str, Any]:
    """
    Instantiate the 4 native ``ragas.metrics.collections`` async scorers.

    LLM-as-judge calls route through ``_ProfileRagasLLM`` (``call_llm`` + ``llm_profiles.yml``),
    while ``AnswerRelevancy`` embeddings use ``OpenAIEmbeddings`` over ``AsyncOpenAI``.

    :param openai_client: Active ``AsyncOpenAI`` client instance.
    :param judge_model: Profile or model identifier from ``llm_profiles.yml`` for judge metrics.
    :param embedding_model: OpenAI embedding model identifier used for ``AnswerRelevancy``.

    :return: Dictionary mapping each key in ``METRIC_KEYS`` to its configured scorer instance.
    """
    llm = _ProfileRagasLLM(model=judge_model)
    embeddings = OpenAIEmbeddings(client=openai_client, model=embedding_model)
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecision(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }


async def score_sample(
    scorers: dict[str, Any],
    *,
    query: str,
    answer: str,
    contexts: list[str],
    ground_truth: str,
) -> dict[str, float | None]:
    """
    Score one evaluated query across all four RAGAS metrics.

    When ``contexts`` is empty (for example after an insufficient-context short-circuit),
    context-dependent RAGAS scorers would raise ``ValueError``, so ``faithfulness`` is
    recorded as ``None`` and ``context_precision`` / ``context_recall`` are recorded as ``0.0``.

    :param scorers: Dictionary of RAGAS metric instances keyed by ``METRIC_KEYS``.
    :param query: Input query string.
    :param answer: Plain-text rendered estimate answer.
    :param contexts: Ordered retrieved chunk texts passed to the estimator LLM.
    :param ground_truth: Reference hours-based estimate text.

    :return: Mapping of the four metric keys to finite scores (or ``None`` when undefined).
    """
    relevancy_result = await scorers["answer_relevancy"].ascore(user_input=query, response=answer)
    answer_relevancy = _extract_finite_score(relevancy_result)

    if not contexts:
        return {
            "faithfulness": None,
            "answer_relevancy": answer_relevancy,
            "context_precision": 0.0,
            "context_recall": 0.0,
        }

    faithfulness_res, precision_res, recall_res = await asyncio.gather(
        scorers["faithfulness"].ascore(user_input=query, response=answer, retrieved_contexts=contexts),
        scorers["context_precision"].ascore(user_input=query, reference=ground_truth, retrieved_contexts=contexts),
        scorers["context_recall"].ascore(user_input=query, retrieved_contexts=contexts, reference=ground_truth),
    )
    return {
        "faithfulness": _extract_finite_score(faithfulness_res),
        "answer_relevancy": answer_relevancy,
        "context_precision": _extract_finite_score(precision_res),
        "context_recall": _extract_finite_score(recall_res),
    }


def compute_metric_averages(per_query: list[dict[str, Any]]) -> dict[str, float | None]:
    """
    Compute per-metric means across evaluated queries, ignoring ``None`` and non-finite entries.

    :param per_query: List of per-query result dictionaries carrying metric values.

    :return: Dictionary mapping each metric key in ``METRIC_KEYS`` to its rounded mean or ``None``.
    """
    averages: dict[str, float | None] = {}
    for metric in METRIC_KEYS:
        finite_values = [
            float(entry[metric])
            for entry in per_query
            if entry.get(metric) is not None and math.isfinite(float(entry[metric]))
        ]
        averages[metric] = round(statistics.fmean(finite_values), 4) if finite_values else None
    return averages


def _format_metric_row(label: str, values: dict[str, Any], *, bold: bool = False) -> str:
    """
    Format one Markdown table row for the four RAGAS metrics.

    :param label: Row label (query ID or ``"Average"``).
    :param values: Mapping containing ``METRIC_KEYS`` floats or ``None``.
    :param bold: Whether to wrap cells in Markdown bold markers.

    :return: Formatted Markdown table row string.
    """
    cells = [f"{values[key]:.4f}" if values.get(key) is not None else "N/A" for key in METRIC_KEYS]
    if bold:
        label = f"**{label}**"
        cells = [f"**{cell}**" for cell in cells]
    return f"| {label} | " + " | ".join(cells) + " |"


def render_markdown_table(per_query: list[dict[str, Any]], averages: dict[str, float | None]) -> str:
    """
    Render the ``4 metrics × N queries + average`` Markdown table.

    :param per_query: Evaluated per-query records.
    :param averages: Per-metric mean scores across evaluated queries.

    :return: Formatted Markdown table string.
    """
    lines = [
        "| Query | Faithfulness | Answer Relevancy | Context Precision | Context Recall |",
        "| :--- | ---: | ---: | ---: | ---: |",
        *(_format_metric_row(entry["id"], entry) for entry in per_query),
        _format_metric_row("Average", averages, bold=True),
    ]
    return "\n".join(lines)


def render_citation_summary(per_query: list[dict[str, Any]]) -> str:
    """
    Render a per-query ``CitationReport`` summary table for stdout and documentation checks.

    :param per_query: Evaluated per-query records carrying serialized ``citation_report`` dicts.

    :return: Markdown summary table covering confidence, hours, and citation line counts.
    """
    lines = [
        "| Query | Confidence | Hours | Contexts | Grounded | Dangling | Insufficient | Verified IDs | Cited Budgets | Dangling IDs |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |",
    ]
    for entry in per_query:
        report = entry.get("citation_report")
        hours = entry.get("total_estimated_hours")
        hours_cell = f"{hours}h" if hours is not None else "N/A"
        if report is None:
            lines.append(
                f"| {entry['id']} | {entry['confidence']} | {hours_cell} | {entry['contexts_count']} "
                "| - | - | - | - | - | - |"
            )
            continue
        verified = ", ".join(str(cid) for cid in report.get("verified_citations", [])) or "none"
        cited_budgets = ", ".join(entry.get("cited_budget_ids", [])) or "none"
        dangling = ", ".join(str(cid) for cid in report.get("dangling_citations", [])) or "none"
        lines.append(
            f"| {entry['id']} | {entry['confidence']} | {hours_cell} | {entry['contexts_count']} "
            f"| {report['grounded_lines']} | {report['dangling_lines']} | {report['insufficient_lines']} "
            f"| {verified} | {cited_budgets} | {dangling} |"
        )
    return "\n".join(lines)


def build_report_payload(
    *,
    judge_model: str,
    embedding_model: str,
    golden_path: Path,
    per_query: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Assemble the complete machine-readable RAGAS evaluation payload.

    :param judge_model: Judge model identifier used for RAGAS scoring.
    :param embedding_model: Embedding model identifier used for retrieval and ``AnswerRelevancy``.
    :param golden_path: Path to the evaluated golden generation file.
    :param per_query: Per-query evaluation records.

    :return: JSON-serializable report dictionary with averages, tables, and per-query details.
    """
    averages = compute_metric_averages(per_query)
    return {
        "judge_model": judge_model,
        "embedding_model": embedding_model,
        "golden_path": golden_path.as_posix(),
        "query_count": len(per_query),
        "averages": averages,
        "table_markdown": render_markdown_table(per_query, averages),
        "citation_summary_markdown": render_citation_summary(per_query),
        "per_query": per_query,
    }


async def evaluate_queries(
    estimator: Any,
    scorers: dict[str, Any],
    entries: list[GoldenGenerationEntry],
    *,
    k: int = DEFAULT_SEARCH_K,
) -> list[dict[str, Any]]:
    """
    Run ``RagEstimator.estimate_from_transcript_with_details`` and RAGAS scoring over ``entries``.

    :param estimator: Configured ``RagEstimator`` (or offline fake in unit tests).
    :param scorers: Dictionary of RAGAS metric instances keyed by ``METRIC_KEYS``.
    :param entries: Golden generation queries to evaluate.
    :param k: Number of top chunks requested from hybrid retrieval.

    :return: List of per-query dictionaries containing answers, scores, and citation audits.
    """
    per_query: list[dict[str, Any]] = []
    for entry in entries:
        estimation = await estimator.estimate_from_transcript_with_details(
            entry.query,
            k=k,
            mode="hybrid",
        )
        contexts = [chunk.content for chunk in estimation.kept_chunks]
        budget_by_chunk = {
            chunk.chunk_id: str(chunk.metadata.get("budget_id") or chunk.document_metadata.get("budget_id") or "")
            for chunk in estimation.kept_chunks
        }
        retrieved_budget_ids = list(dict.fromkeys(bid for bid in budget_by_chunk.values() if bid))
        verified_ids = estimation.citation_report.verified_citations if estimation.citation_report is not None else []
        cited_budget_ids = list(dict.fromkeys(budget_by_chunk[cid] for cid in verified_ids if budget_by_chunk.get(cid)))
        answer = render_estimate_text(estimation.estimate)
        scores = await score_sample(
            scorers,
            query=entry.query,
            answer=answer,
            contexts=contexts,
            ground_truth=entry.ground_truth,
        )
        # Map each kept chunk ID (as a string for JSON object keys) and each line's
        # cited chunks back to their parent budget ID for direct golden-set comparison.
        chunk_budgets = {str(cid): bid for cid, bid in budget_by_chunk.items() if bid}
        citation_report_dict: dict[str, Any] | None = None
        if estimation.citation_report is not None:
            citation_report_dict = estimation.citation_report.model_dump()
            for line in citation_report_dict["lines"]:
                line["cited_budget_ids"] = list(
                    dict.fromkeys(
                        budget_by_chunk[cid]
                        for cid in line["cited_chunk_ids"]
                        if budget_by_chunk.get(cid)
                    )
                )
        per_query.append(
            {
                "id": entry.id,
                "sector": entry.sector,
                "query": entry.query,
                "relevant_budget_ids": entry.relevant_budget_ids,
                "retrieved_budget_ids": retrieved_budget_ids,
                "cited_budget_ids": cited_budget_ids,
                "chunk_budgets": chunk_budgets,
                "ground_truth": entry.ground_truth,
                "answer": answer,
                "contexts_count": len(contexts),
                "confidence": estimation.estimate.confidence,
                "total_estimated_hours": estimation.estimate.total_estimated_hours,
                "duration_weeks": estimation.estimate.duration_weeks,
                "citation_report": citation_report_dict,
                **scores,
            }
        )
    return per_query


async def _execute_live_evaluation(
    entries: list[GoldenGenerationEntry],
    *,
    judge_model: str,
    golden_path: Path,
    settings: Settings,
    api_key: str,
) -> dict[str, Any]:
    """
    Wire live PostgreSQL retrieval, ``RagEstimator``, and ``ragas`` OpenAI scorers for evaluation.

    :param entries: Validated golden generation entries to evaluate.
    :param judge_model: OpenAI chat judge model name.
    :param golden_path: Path to the loaded golden generation JSON file.
    :param settings: Loaded application ``Settings`` with ``LITELLM_LOCAL_MODEL_COST_MAP`` applied.
    :param api_key: Validated non-empty OpenAI API key.

    :return: Structured evaluation report payload.
    """
    pool = await open_pool(settings)
    try:
        async with AsyncOpenAI(api_key=api_key, max_retries=0) as openai_client:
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
            scorers = build_ragas_scorers(
                openai_client,
                judge_model=judge_model,
                embedding_model=settings.embedding_model,
            )
            per_query = await evaluate_queries(estimator, scorers, entries)
    finally:
        await close_pool(pool)

    return build_report_payload(
        judge_model=judge_model,
        embedding_model=settings.embedding_model,
        golden_path=golden_path,
        per_query=per_query,
    )


def main(argv: list[str] | None = None) -> int:
    """
    CLI entrypoint running the 4-metric RAGAS baseline evaluation and saving JSON output.

    :param argv: Optional CLI argument list (defaults to ``sys.argv[1:]``).

    :return: Exit code ``0`` on success, ``1`` on validation, missing key, or runtime error.
    """
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        prog="python scripts/eval_ragas_ps11.py",
        description="Evaluate grounded RAG estimates across Faithfulness, Answer Relevancy, Context Precision, and Context Recall.",
    )
    parser.add_argument(
        "--golden",
        type=Path,
        default=_DEFAULT_GOLDEN_PATH,
        help=f"Path to golden generation JSON file (default: {_DEFAULT_GOLDEN_PATH}).",
    )
    parser.add_argument(
        "--judge-model",
        default=_DEFAULT_JUDGE_MODEL,
        help=f"Logical profile or model from llm_profiles.yml for RAGAS judge metrics (default: {_DEFAULT_JUDGE_MODEL}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of golden queries to evaluate (must be >= 1).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_DEFAULT_OUTPUT_PATH,
        help=f"UTF-8 JSON output file path (default: {_DEFAULT_OUTPUT_PATH}).",
    )
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        print(f"Error: --limit must be >= 1 (got {args.limit}).", file=sys.stderr)
        return 1
    if not args.judge_model.strip():
        print("Error: --judge-model must be non-empty.", file=sys.stderr)
        return 1

    try:
        entries = load_golden_generation_set(args.golden)
        if args.limit is not None:
            entries = entries[: args.limit]
        settings = get_settings()
        if settings.openai_api_key is None or not settings.openai_api_key.get_secret_value().strip():
            raise RuntimeError("OPENAI_API_KEY is required to run RAGAS evaluation.")
        api_key = settings.openai_api_key.get_secret_value()

        # psycopg async pools cannot run on Windows' default ProactorEventLoop.
        loop_factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None
        report = asyncio.run(
            _execute_live_evaluation(
                entries,
                judge_model=args.judge_model.strip(),
                golden_path=args.golden,
                settings=settings,
                api_key=api_key,
            ),
            loop_factory=loop_factory,
        )
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    print(report["table_markdown"])
    print()
    print(report["citation_summary_markdown"])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
