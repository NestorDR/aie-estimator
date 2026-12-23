# tests/scripts/test_eval_ragas_ps11.py
"""
Offline unit tests for ``scripts/eval_ragas_ps11.py`` and ``golden_generation_ps11.json``.

Validates golden generation dataset schema and alignment with Session 10 retrieval queries,
hours-based ``render_estimate_text``, RAGAS 4-metric scoring with mocked scorers (including
``NaN`` and empty-context edge cases), Markdown/JSON reporting, and fail-fast CLI validation.
"""

# --- Python Standard Library ---
import asyncio
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

# --- Third Party Libraries ---
import pytest
from pydantic import BaseModel, SecretStr

# --- App modules ---
from aie_estimator.foundation.llm import GenerationOptions
from aie_estimator.schemas.rag_estimation import (
    Assumption,
    CitationReport,
    Estimate,
    LineCitation,
    RagEstimationResult,
    SourceCitation,
    SourceReference,
    TaskItem,
    WorkModule,
)
from aie_estimator.schemas.search import DEFAULT_SEARCH_K, SearchMode, SearchResult
from aie_estimator.utils.constants import DEFAULT_FAST_PROFILE
from scripts import eval_ragas_ps11


class _DummyJudgeResponse(BaseModel):
    """Minimal Pydantic schema for testing ``_ProfileRagasLLM``."""

    verdict: str


@dataclass(frozen=True)
class _FakeMetricResult:
    """Minimal stand-in for ``ragas.metrics.result.MetricResult``."""

    value: float


class _FakeScorer:
    """Deterministic async scorer recording ``ascore`` keyword arguments."""

    def __init__(self, scores: list[float]) -> None:
        """
        Configure a queue of scores returned across sequential ``ascore`` calls.

        :param scores: Sequence of float values (including optional ``nan``) to emit.
        """
        self._scores = list(scores)
        self.calls: list[dict[str, Any]] = []

    async def ascore(self, **kwargs: Any) -> _FakeMetricResult:
        """
        Record call arguments and return the next configured ``_FakeMetricResult``.

        :param kwargs: Metric-specific keyword arguments passed by ``score_sample``.

        :return: ``_FakeMetricResult`` holding the configured float value.
        """
        self.calls.append(kwargs)
        value = self._scores.pop(0) if self._scores else 0.0
        return _FakeMetricResult(value=value)


class _FakeRagEstimator:
    """Offline stand-in for ``RagEstimator`` returning canned ``RagEstimationResult`` objects."""

    def __init__(self, results_by_query: dict[str, RagEstimationResult]) -> None:
        """
        Configure canned estimation outcomes keyed by raw query text.

        :param results_by_query: Mapping from query string to ``RagEstimationResult``.
        """
        self._results_by_query = results_by_query
        self.calls: list[dict[str, Any]] = []

    async def estimate_from_transcript_with_details(
        self,
        transcript: str,
        *,
        k: int = DEFAULT_SEARCH_K,
        mode: SearchMode = "vector",
        idempotency_key: str | None = None,
    ) -> RagEstimationResult:
        """
        Record call parameters and return the matching canned ``RagEstimationResult``.

        :param transcript: Query or transcript text.
        :param k: Top-k chunk count requested.
        :param mode: Retrieval strategy.
        :param idempotency_key: Optional idempotency key.

        :return: Canned ``RagEstimationResult``.
        """
        self.calls.append({"transcript": transcript, "k": k, "mode": mode, "idempotency_key": idempotency_key})
        return self._results_by_query[transcript]


def _make_chunk(chunk_id: int, content: str, *, budget_id: str | None = None) -> SearchResult:
    """
    Build a minimal ``SearchResult`` fixture for evaluation tests.

    :param chunk_id: Chunk identifier.
    :param content: Chunk text content.
    :param budget_id: Optional parent budget identifier stored in metadata.

    :return: Populated ``SearchResult``.
    """
    return SearchResult(
        chunk_id=chunk_id,
        document_id=1,
        chunk_type="budget_component",
        document_type="historical_budget",
        content=content,
        distance=0.2,
        metadata={"budget_id": budget_id} if budget_id else {},
    )


def _make_mixed_estimate() -> Estimate:
    """
    Build a valid ``Estimate`` mixing one grounded task and one ungrounded abstention task.

    :return: Populated ``Estimate`` instance.
    """
    return Estimate(
        total_estimated_hours=120,
        duration_weeks=4,
        modules=[
            WorkModule(
                name="Core Auth",
                tasks=[
                    TaskItem(
                        name="OAuth2 backend",
                        estimated_hours=120,
                        grounded=True,
                        sources=[SourceReference(chunk_id=10, document_id=1, evidence="OAuth2 backend: 120h")],
                    )
                ],
            ),
            WorkModule(
                name="Fraud",
                tasks=[
                    TaskItem(
                        name="Real-time fraud detection",
                        estimated_hours=None,
                        grounded=False,
                        sources=[],
                    )
                ],
            ),
        ],
        sources=[SourceCitation(chunk_id=10, relevance="high", used_for="OAuth2 reference")],
        assumptions=[
            Assumption(
                description="Fraud detection excluded due to missing historical data.",
                impact="high",
                rationale="No fraud detection component exists in retrieved budgets.",
            )
        ],
        confidence="medium",
        reasoning="Grounded OAuth2 from chunk 10; abstained on fraud detection.",
        insufficient_context_explanation=None,
    )


def _make_insufficient_estimate() -> Estimate:
    """
    Build an ``Estimate`` with ``confidence="insufficient"``.

    :return: Insufficient-context ``Estimate`` instance.
    """
    return Estimate(
        total_estimated_hours=None,
        duration_weeks=None,
        modules=[],
        sources=[],
        assumptions=[],
        confidence="insufficient",
        reasoning="No historical budgets crossed the relevance threshold.",
        insufficient_context_explanation="Retrieved budgets did not match requested capabilities.",
    )


def test_golden_generation_ps11_matches_s10_queries_and_has_hours_ground_truth() -> None:
    """
    GIVEN ``backend/data/samples/golden_generation_ps11.json`` and ``golden_retrieval_s10.json``
    WHEN both files are loaded and compared
    THEN ``golden_generation_ps11.json`` contains Q1-Q5 with matching sectors, queries, budget IDs, and hours-based ``ground_truth``.
    """
    s10_path = eval_ragas_ps11._BACKEND_DIR / "data" / "samples" / "golden_retrieval_s10.json"
    s10_entries = json.loads(s10_path.read_text(encoding="utf-8"))
    ps11_raw = json.loads(eval_ragas_ps11._DEFAULT_GOLDEN_PATH.read_text(encoding="utf-8"))
    ps11_entries = eval_ragas_ps11.load_golden_generation_set(eval_ragas_ps11._DEFAULT_GOLDEN_PATH)

    assert len(ps11_entries) == 5
    assert [entry.id for entry in ps11_entries] == [item["id"] for item in s10_entries] == ["Q1", "Q2", "Q3", "Q4", "Q5"]
    for gen_entry, gen_raw, ret_item in zip(ps11_entries, ps11_raw, s10_entries, strict=True):
        assert gen_entry.sector == ret_item["sector"]
        assert gen_entry.query == ret_item["query"]
        assert gen_raw["relevant_budget_ids"] == ret_item["relevant_budget_ids"]
        assert "hours" in gen_entry.ground_truth.lower()


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ([], r"non-empty JSON array"),
        (["bad"], r"Input should be an object"),
        (
            [{"id": "Q1", "sector": "finance", "query": "Test", "ground_truth": "  "}],
            r"at least 1 character",
        ),
    ],
    ids=["empty-array", "non-object", "blank-ground-truth"],
)
def test_load_golden_generation_set_rejects_malformed_entries(
    tmp_path: Path,
    payload: Any,
    match: str,
) -> None:
    """
    GIVEN a malformed golden generation JSON file
    WHEN ``load_golden_generation_set`` parses it
    THEN ``ValueError`` is raised describing the schema violation.

    :param tmp_path: Temporary directory fixture.
    :param payload: Malformed JSON structure.
    :param match: Expected exception regex pattern.
    """
    bad_file = tmp_path / "bad_golden_gen.json"
    bad_file.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        eval_ragas_ps11.load_golden_generation_set(bad_file)


def test_render_estimate_text_handles_mixed_and_insufficient_estimates() -> None:
    """
    GIVEN a mixed Estimate (grounded + ungrounded tasks) and an insufficient Estimate
    WHEN ``render_estimate_text`` renders each
    THEN mixed output preserves hours without inventing hours or emitting analysis metadata tags, and insufficient output includes the abstention explanation.
    """
    mixed_text = eval_ragas_ps11.render_estimate_text(_make_mixed_estimate())
    assert "Total estimated hours: 120h" in mixed_text
    assert "Duration: 4 weeks" in mixed_text
    assert "OAuth2 backend: 120h" in mixed_text
    assert "Real-time fraud detection: insufficient historical data" in mixed_text
    assert "Fraud detection excluded due to missing historical data." in mixed_text
    assert "Reasoning: Grounded OAuth2 from chunk 10; abstained on fraud detection." in mixed_text
    for tag in ("[grounded]", "[ungrounded]", "[high]", "[medium]", "Confidence:"):
        assert tag not in mixed_text

    insufficient_text = eval_ragas_ps11.render_estimate_text(_make_insufficient_estimate())
    assert "Insufficient context to produce a grounded estimate." in insufficient_text
    assert "Retrieved budgets did not match requested capabilities." in insufficient_text
    assert "Confidence:" not in insufficient_text


def test_score_sample_and_compute_metric_averages_handle_nan_and_empty_contexts() -> None:
    """
    GIVEN mocked RAGAS scorers emitting ``NaN`` and a sample with empty contexts
    WHEN ``score_sample`` and ``compute_metric_averages`` execute
    THEN empty contexts skip context-dependent metrics safely and ``NaN`` values are excluded from averages.
    """
    scorers = {
        "faithfulness": _FakeScorer([math.nan]),
        "answer_relevancy": _FakeScorer([0.8, 0.2]),
        "context_precision": _FakeScorer([0.9]),
        "context_recall": _FakeScorer([0.75]),
    }

    non_empty_scores = asyncio.run(
        eval_ragas_ps11.score_sample(
            scorers,
            query="Q1 query",
            answer="Q1 answer",
            contexts=["Chunk A"],
            ground_truth="Q1 truth",
        )
    )
    assert non_empty_scores == {
        "faithfulness": None,
        "answer_relevancy": 0.8,
        "context_precision": 0.9,
        "context_recall": 0.75,
    }
    assert scorers["faithfulness"].calls == [
        {"user_input": "Q1 query", "response": "Q1 answer", "retrieved_contexts": ["Chunk A"]}
    ]
    assert scorers["context_precision"].calls == [
        {"user_input": "Q1 query", "reference": "Q1 truth", "retrieved_contexts": ["Chunk A"]}
    ]
    assert scorers["context_recall"].calls == [
        {"user_input": "Q1 query", "retrieved_contexts": ["Chunk A"], "reference": "Q1 truth"}
    ]

    empty_ctx_scores = asyncio.run(
        eval_ragas_ps11.score_sample(
            scorers,
            query="Q2 query",
            answer="Insufficient context",
            contexts=[],
            ground_truth="Q2 truth",
        )
    )
    assert empty_ctx_scores == {
        "faithfulness": None,
        "answer_relevancy": 0.2,
        "context_precision": 0.0,
        "context_recall": 0.0,
    }
    # Faithfulness/precision/recall should not have been called a second time when contexts=[].
    assert len(scorers["faithfulness"].calls) == 1

    averages = eval_ragas_ps11.compute_metric_averages([non_empty_scores, empty_ctx_scores])
    assert averages == {
        "faithfulness": None,
        "answer_relevancy": 0.5,
        "context_precision": 0.45,
        "context_recall": 0.375,
    }


def test_evaluate_queries_and_build_report_payload_produces_tables_and_json() -> None:
    """
    GIVEN a fake ``RagEstimator`` and fake ``RagasScorers`` over 2 golden entries
    WHEN ``evaluate_queries`` and ``build_report_payload`` run
    THEN ``RagEstimator`` is called in ``hybrid`` mode and the payload contains valid tables, averages, and citation summaries.
    """
    q1 = eval_ragas_ps11.GoldenGenerationEntry(
        id="Q1",
        sector="finance",
        query="Mobile banking OAuth2",
        relevant_budget_ids=["BUD-2024-001"],
        ground_truth="120 hours for OAuth2.",
    )
    q2 = eval_ragas_ps11.GoldenGenerationEntry(
        id="Q2",
        sector="ecommerce",
        query="Custom unknown scope",
        ground_truth="460 hours reference.",
    )

    q1_report = CitationReport(
        total_lines=2,
        grounded_lines=1,
        dangling_lines=0,
        insufficient_lines=1,
        verified_citations=[10],
        dangling_citations=[],
        lines=[
            LineCitation(
                module_name="Core Auth",
                task_name="OAuth2 backend",
                status="grounded",
                cited_chunk_ids=[10],
                missing_chunk_ids=[],
            ),
            LineCitation(
                module_name="Fraud",
                task_name="Real-time fraud detection",
                status="insufficient",
                cited_chunk_ids=[],
                missing_chunk_ids=[],
            ),
        ],
    )
    estimator = _FakeRagEstimator(
        {
            q1.query: RagEstimationResult(
                estimate=_make_mixed_estimate(),
                kept_chunks=[_make_chunk(10, "OAuth2 backend: 120h", budget_id="BUD-2024-001")],
                citation_report=q1_report,
            ),
            q2.query: RagEstimationResult(
                estimate=_make_insufficient_estimate(),
                kept_chunks=[],
                citation_report=None,
            ),
        }
    )
    scorers = {
        "faithfulness": _FakeScorer([0.95]),
        "answer_relevancy": _FakeScorer([0.75, 0.15]),
        "context_precision": _FakeScorer([1.0]),
        "context_recall": _FakeScorer([0.8]),
    }

    per_query = asyncio.run(eval_ragas_ps11.evaluate_queries(estimator, scorers, [q1, q2]))
    assert all(call["mode"] == "hybrid" and call["k"] == DEFAULT_SEARCH_K for call in estimator.calls)

    payload = eval_ragas_ps11.build_report_payload(
        judge_model="gpt-4o-mini",
        embedding_model="text-embedding-3-small",
        golden_path=eval_ragas_ps11._DEFAULT_GOLDEN_PATH,
        per_query=per_query,
    )
    assert payload["query_count"] == 2
    assert payload["averages"] == {
        "faithfulness": 0.95,
        "answer_relevancy": 0.45,
        "context_precision": 0.5,
        "context_recall": 0.4,
    }
    assert "| Q1 | 0.9500 | 0.7500 | 1.0000 | 0.8000 |" in payload["table_markdown"]
    assert "| Q2 | N/A | 0.1500 | 0.0000 | 0.0000 |" in payload["table_markdown"]
    assert "| **Average** | **0.9500** | **0.4500** | **0.5000** | **0.4000** |" in payload["table_markdown"]
    assert "| Q1 | medium | 120h | 1 | 1 | 0 | 1 | 10 | BUD-2024-001 | none |" in payload["citation_summary_markdown"]
    assert "| Q2 | insufficient | N/A | 0 | - | - | - | - | - | - |" in payload["citation_summary_markdown"]
    assert per_query[0]["relevant_budget_ids"] == ["BUD-2024-001"]
    assert per_query[0]["retrieved_budget_ids"] == ["BUD-2024-001"]
    assert per_query[0]["cited_budget_ids"] == ["BUD-2024-001"]
    assert per_query[0]["chunk_budgets"] == {"10": "BUD-2024-001"}
    assert per_query[0]["citation_report"]["lines"][0]["cited_budget_ids"] == ["BUD-2024-001"]
    assert per_query[0]["citation_report"]["lines"][1]["cited_budget_ids"] == []


def test_profile_ragas_llm_and_build_ragas_scorers_route_through_call_llm() -> None:
    """
    GIVEN ``_ProfileRagasLLM`` and ``build_ragas_scorers``
    WHEN ``agenerate``, ``generate``, and ``build_ragas_scorers`` are invoked
    THEN async calls route via ``call_llm`` with ``GenerationOptions(model=...)`` and sync calls fail fast.
    """
    adapter = eval_ragas_ps11._ProfileRagasLLM(model=DEFAULT_FAST_PROFILE)
    expected = _DummyJudgeResponse(verdict="pass")

    with patch.object(
        eval_ragas_ps11,
        "call_llm",
        new=AsyncMock(return_value={"result": expected}),
    ) as mock_call_llm:
        actual = asyncio.run(adapter.agenerate("Judge this claim", _DummyJudgeResponse))

    assert actual is expected
    mock_call_llm.assert_awaited_once_with(
        user_prompt="Judge this claim",
        system_prompt=None,
        opts=GenerationOptions(model=DEFAULT_FAST_PROFILE),
        response_model=_DummyJudgeResponse,
    )

    with pytest.raises(NotImplementedError, match=r"Use async RAGAS scoring"):
        adapter.generate("Judge this claim", _DummyJudgeResponse)

    with (
        patch.object(eval_ragas_ps11, "OpenAIEmbeddings", return_value="fake-embeddings"),
        patch.object(eval_ragas_ps11, "Faithfulness", return_value="f") as mock_faith,
        patch.object(eval_ragas_ps11, "AnswerRelevancy", return_value="ar") as mock_ar,
        patch.object(eval_ragas_ps11, "ContextPrecision", return_value="cp") as mock_cp,
        patch.object(eval_ragas_ps11, "ContextRecall", return_value="cr") as mock_cr,
    ):
        scorers = eval_ragas_ps11.build_ragas_scorers(
            MagicMock(),
            judge_model=DEFAULT_FAST_PROFILE,
            embedding_model="text-embedding-3-small",
        )

    assert scorers == {
        "faithfulness": "f",
        "answer_relevancy": "ar",
        "context_precision": "cp",
        "context_recall": "cr",
    }
    assert isinstance(mock_faith.call_args.kwargs["llm"], eval_ragas_ps11._ProfileRagasLLM)
    assert mock_faith.call_args.kwargs["llm"].model == DEFAULT_FAST_PROFILE
    assert mock_ar.call_args.kwargs["embeddings"] == "fake-embeddings"
    mock_cp.assert_called_once()
    mock_cr.assert_called_once()


def test_main_fails_fast_when_openai_key_missing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN Settings without ``OPENAI_API_KEY``
    WHEN ``eval_ragas_ps11.main`` runs
    THEN it exits with code 1 and prints an error to stderr without calling ``_execute_live_evaluation``.

    :param capsys: Pytest stdout/stderr capture fixture.
    """
    mock_settings = MagicMock()
    mock_settings.openai_api_key = None

    with (
        patch.object(eval_ragas_ps11, "get_settings", return_value=mock_settings),
        patch.object(eval_ragas_ps11, "_execute_live_evaluation", new_callable=AsyncMock) as mock_live,
    ):
        exit_code = eval_ragas_ps11.main([])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "OPENAI_API_KEY is required" in captured.err
    mock_live.assert_not_called()


@pytest.mark.parametrize(
    ("argv", "expected_err"),
    [
        (["--limit", "0"], "--limit must be >= 1"),
        (["--judge-model", "   "], "--judge-model must be non-empty"),
        (["--golden", "nonexistent_golden_ps11.json"], "No such file"),
    ],
    ids=["invalid-limit", "blank-judge-model", "missing-golden"],
)
def test_main_returns_one_on_invalid_cli_args_or_missing_golden(
    argv: list[str],
    expected_err: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN invalid CLI arguments or a missing golden file path
    WHEN ``eval_ragas_ps11.main`` runs
    THEN exit code is 1 and stderr reports the validation or file error.

    :param argv: CLI argument list triggering failure.
    :param expected_err: Expected substring in stderr.
    :param capsys: Pytest stdout/stderr capture fixture.
    """
    exit_code = eval_ragas_ps11.main(argv)

    captured = capsys.readouterr()
    assert exit_code == 1
    assert expected_err in captured.err


def test_main_respects_limit_and_writes_json_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN ``--limit 2``, ``--judge-model``, and ``--output`` with a mocked live runner
    WHEN ``eval_ragas_ps11.main`` executes
    THEN exit code is 0, only 2 entries are evaluated, valid JSON is persisted, and tables print to stdout.

    :param tmp_path: Temporary directory fixture.
    :param capsys: Pytest stdout/stderr capture fixture.
    """
    output_path = tmp_path / "evals" / "baseline.json"
    mock_settings = MagicMock()
    mock_settings.openai_api_key = SecretStr("sk-test-key")
    captured_entries: list[eval_ragas_ps11.GoldenGenerationEntry] = []

    async def _stub_live(
        entries: list[eval_ragas_ps11.GoldenGenerationEntry],
        *,
        judge_model: str,
        golden_path: Path,
        settings: Any,
        api_key: str,
    ) -> dict[str, Any]:
        assert api_key == "sk-test-key"
        captured_entries.extend(entries)
        per_query = [
            {
                "id": entry.id,
                "sector": entry.sector,
                "query": entry.query,
                "ground_truth": entry.ground_truth,
                "answer": "Total estimated hours: 480h",
                "contexts_count": 3,
                "confidence": "high",
                "total_estimated_hours": 480,
                "duration_weeks": 12,
                "citation_report": None,
                "faithfulness": 0.9,
                "answer_relevancy": 0.7,
                "context_precision": 0.85,
                "context_recall": 0.8,
            }
            for entry in entries
        ]
        return eval_ragas_ps11.build_report_payload(
            judge_model=judge_model,
            embedding_model="text-embedding-3-small",
            golden_path=golden_path,
            per_query=per_query,
        )

    with (
        patch.object(eval_ragas_ps11, "get_settings", return_value=mock_settings),
        patch.object(eval_ragas_ps11, "_execute_live_evaluation", side_effect=_stub_live),
    ):
        exit_code = eval_ragas_ps11.main(
            ["--limit", "2", "--judge-model", DEFAULT_FAST_PROFILE, "--output", str(output_path)]
        )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    assert [entry.id for entry in captured_entries] == ["Q1", "Q2"]
    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved["judge_model"] == DEFAULT_FAST_PROFILE
    assert saved["query_count"] == 2
    assert "| **Average** |" in captured.out
    assert "| Query | Confidence |" in captured.out
