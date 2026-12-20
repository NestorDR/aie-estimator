# tests/scripts/test_eval_reranking_s10.py
"""
Offline unit tests for the ``scripts/eval_reranking_s10.py`` A/B/C/D benchmark CLI.

Verifies golden-set loading and validation, ``Precision@k`` and unique-budget ``Recall@k``
grading, 4-configuration warmup/measured execution with a fake async retriever,
Markdown/JSON rendering, and CLI argument guards.
"""

# --- Python Standard Library ---
import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from aie_estimator.schemas.search import SearchFilters, SearchMode, SearchResponse, SearchResult
from scripts import eval_reranking_s10


def _make_result(
    *,
    chunk_id: int,
    budget_id: str | None = None,
    doc_budget_id: str | None = None,
) -> SearchResult:
    """
    Build a minimal ``SearchResult`` carrying ``budget_id`` in chunk or document metadata.

    :param chunk_id: Synthetic chunk identifier.
    :param budget_id: Optional ``budget_id`` placed in chunk ``metadata``.
    :param doc_budget_id: Optional ``budget_id`` placed in ``document_metadata``.

    :return: Populated ``SearchResult`` instance.
    """
    return SearchResult(
        chunk_id=chunk_id,
        document_id=chunk_id,
        chunk_type="budget_component",
        document_type="historical_budget",
        content=f"Chunk {chunk_id}",
        distance=0.25,
        metadata={"budget_id": budget_id} if budget_id is not None else {},
        document_metadata={"budget_id": doc_budget_id} if doc_budget_id is not None else {},
    )


class _FakeRetriever:
    """Deterministic offline stand-in for ``SemanticRetriever`` recording every search call."""

    def __init__(self, responses_by_key: dict[tuple[SearchMode, bool, str], list[SearchResult]]) -> None:
        """
        Configure canned search results keyed by ``(mode, rerank, query)``.

        :param responses_by_key: Mapping returning ranked ``SearchResult`` lists per configuration and query.
        """
        self._responses_by_key = responses_by_key
        self.calls: list[dict[str, Any]] = []

    async def search(
        self,
        *,
        query: str,
        k: int,
        mode: SearchMode = "vector",
        filters: SearchFilters | None = None,
        distance_threshold: float | None = None,
        max_chunks_per_document: int | None = None,
        rerank: bool | None = None,
    ) -> SearchResponse:
        """
        Record invocation parameters and return deterministic results and stage timings.

        :param query: Search query string.
        :param k: Requested top-k ceiling.
        :param mode: Retrieval strategy.
        :param filters: Optional metadata filters pinning document family.
        :param distance_threshold: Optional cosine-distance cutoff.
        :param max_chunks_per_document: Optional per-document cap.
        :param rerank: Whether reranking is active.

        :return: Deterministic ``SearchResponse`` with predictable stage timings.
        """
        is_rerank = bool(rerank)
        self.calls.append(
            {
                "query": query,
                "k": k,
                "mode": mode,
                "filters": filters,
                "distance_threshold": distance_threshold,
                "max_chunks_per_document": max_chunks_per_document,
                "rerank": is_rerank,
            }
        )
        results = self._responses_by_key.get((mode, is_rerank, query), [])[:k]
        return SearchResponse(
            query=query,
            k=k,
            mode=mode,
            search_time_ms=80 if is_rerank else 30,
            embedding_time_ms=20,
            db_time_ms=10,
            reranked=is_rerank,
            rerank_time_ms=50 if is_rerank else 0,
            low_confidence=len(results) == 0,
            results=results,
        )


def test_load_golden_set_reads_bundled_sample_file() -> None:
    """
    GIVEN the committed golden retrieval JSON file in ``backend/data/samples``
    WHEN ``load_golden_set`` parses it
    THEN all 5 labeled queries load with non-empty fields and ``relevant_budget_ids``.
    """
    queries = eval_reranking_s10.load_golden_set(eval_reranking_s10._DEFAULT_GOLDEN_SET)

    assert len(queries) == 5
    assert [q.id for q in queries] == ["Q1", "Q2", "Q3", "Q4", "Q5"]
    assert all(q.relevant_budget_ids for q in queries)


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ([], r"non-empty JSON array"),
        (["not-an-object"], r"must be a JSON object"),
        ([{"id": "", "sector": "finance", "query": "test", "relevant_budget_ids": ["B1"]}], r"requires non-empty"),
        ([{"id": "Q1", "sector": "finance", "query": "test", "relevant_budget_ids": []}], r"relevant_budget_ids"),
    ],
    ids=["empty-array", "non-object-entry", "blank-id", "empty-relevant-ids"],
)
def test_load_golden_set_rejects_malformed_entries(
    tmp_path: Path,
    payload: Any,
    match: str,
) -> None:
    """
    GIVEN a malformed golden-set JSON file
    WHEN ``load_golden_set`` parses it
    THEN ``ValueError`` is raised describing the schema violation.

    :param tmp_path: Temporary directory fixture.
    :param payload: Malformed JSON structure to write.
    :param match: Expected error regex pattern.
    """
    bad_file = tmp_path / "bad_golden.json"
    bad_file.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        eval_reranking_s10.load_golden_set(bad_file)


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (_make_result(chunk_id=1, budget_id="BUD-1", doc_budget_id="BUD-2"), "BUD-1"),
        (_make_result(chunk_id=2, budget_id=None, doc_budget_id="BUD-2"), "BUD-2"),
        (_make_result(chunk_id=3, budget_id=None, doc_budget_id=None), None),
    ],
    ids=["chunk-metadata-priority", "document-metadata-fallback", "missing-budget-id"],
)
def test_extract_budget_id_checks_chunk_then_document_metadata(
    result: SearchResult,
    expected: str | None,
) -> None:
    """
    GIVEN a ``SearchResult`` with ``budget_id`` in chunk metadata, document metadata, or neither
    WHEN ``extract_budget_id`` inspects it
    THEN chunk metadata takes precedence, falling back to document metadata or ``None``.

    :param result: Input ``SearchResult``.
    :param expected: Expected extracted ``budget_id`` or ``None``.
    """
    assert eval_reranking_s10.extract_budget_id(result) == expected


@pytest.mark.parametrize(
    ("results", "relevant", "k", "expected_p", "expected_r"),
    [
        (
            [
                _make_result(chunk_id=1, budget_id="B1"),
                _make_result(chunk_id=2, budget_id="B1"),
                _make_result(chunk_id=3, doc_budget_id="B2"),
                _make_result(chunk_id=4, budget_id="B9"),
                _make_result(chunk_id=5, budget_id="B8"),
            ],
            ["B1", "B2"],
            5,
            0.6,
            1.0,
        ),
        (
            [
                _make_result(chunk_id=1, budget_id="B1"),
                _make_result(chunk_id=2, budget_id="B1"),
            ],
            ["B1", "B2"],
            5,
            0.4,
            0.5,
        ),
        (
            [_make_result(chunk_id=1, budget_id="B1")],
            ["B1"],
            0,
            0.0,
            1.0,
        ),
    ],
    ids=["full-k-with-duplicates", "below-k-partial-recall", "zero-k-guard"],
)
def test_grade_results_computes_precision_and_unique_budget_recall(
    results: list[SearchResult],
    relevant: list[str],
    k: int,
    expected_p: float,
    expected_r: float,
) -> None:
    """
    GIVEN retrieved chunks and ground-truth ``relevant_budget_ids``
    WHEN ``grade_results`` scores them
    THEN ``Precision@k`` divides relevant hits by ``k`` and ``Recall@k`` counts unique relevant budgets.

    :param results: Retrieved ``SearchResult`` items.
    :param relevant: Expected ``budget_id`` labels.
    :param k: Requested top-k ceiling.
    :param expected_p: Expected ``Precision@k``.
    :param expected_r: Expected unique-budget ``Recall@k``.
    """
    precision, recall, retrieved_ids = eval_reranking_s10.grade_results(results, relevant, k)

    assert precision == pytest.approx(expected_p)
    assert recall == pytest.approx(expected_r)
    assert len(retrieved_ids) == len(results)


def test_run_benchmark_executes_all_four_configs_with_warmup_and_stage_metrics() -> None:
    """
    GIVEN a fake retriever returning better results when ``rerank=True``
    WHEN ``run_benchmark`` runs across 2 golden queries with ``runs=2``
    THEN all 4 configs (A/B/C/D) execute ``(1 + runs) * len(queries)`` searches,
         stage timings and ``queries_below_k`` aggregate accurately, and Markdown renders cleanly.
    """
    q1 = eval_reranking_s10.GoldenQuery(
        id="Q1",
        sector="finance",
        query="banking ledger",
        relevant_budget_ids=["B1", "B2"],
    )
    q2 = eval_reranking_s10.GoldenQuery(
        id="Q2",
        sector="healthcare",
        query="fhir telemedicine",
        relevant_budget_ids=["B3"],
    )
    low_results = [_make_result(chunk_id=1, budget_id="B1"), _make_result(chunk_id=2, budget_id="B9")]
    high_results = [
        _make_result(chunk_id=1, budget_id="B1"),
        _make_result(chunk_id=2, budget_id="B2"),
        _make_result(chunk_id=3, budget_id="B1"),
        _make_result(chunk_id=4, budget_id="B2"),
        _make_result(chunk_id=5, budget_id="B9"),
    ]
    q2_results = [_make_result(chunk_id=10, budget_id="B3")] * 5

    retriever = _FakeRetriever(
        {
            ("vector", False, q1.query): low_results,
            ("hybrid", False, q1.query): low_results,
            ("vector", True, q1.query): high_results,
            ("hybrid", True, q1.query): high_results,
            ("vector", False, q2.query): q2_results,
            ("hybrid", False, q2.query): q2_results,
            ("vector", True, q2.query): q2_results,
            ("hybrid", True, q2.query): q2_results,
        }
    )

    report = asyncio.run(
        eval_reranking_s10.run_benchmark(
            retriever,
            [q1, q2],
            k=5,
            runs=2,
            cold_reranker_load_ms=1234.5,
            reranker_model="cross-encoder/test",
            effective_distance_threshold=0.6,
            effective_max_chunks_per_document=2,
        )
    )

    # 4 configs * 2 queries * (1 warmup + 2 measured runs) = 24 calls.
    assert len(retriever.calls) == 24
    assert all(call["filters"] == SearchFilters(document_types=["historical_budget"]) for call in retriever.calls)
    configs = {entry["config"]: entry for entry in report["configs"]}
    assert list(configs) == ["A", "B", "C", "D"]

    # Config A had 2/5 results for Q1 (P@5=0.2, R@5=0.5) and 5/5 for Q2 (P@5=1.0, R@5=1.0).
    assert configs["A"]["mean_precision_at_k"] == pytest.approx(0.6)
    assert configs["A"]["mean_recall_at_k"] == pytest.approx(0.75)
    assert configs["A"]["queries_below_k"] == ["Q1"]
    assert configs["A"]["median_rerank_ms"] == 0.0

    # Config D had 4/5 relevant for Q1 (P@5=0.8, R@5=1.0) and 5/5 for Q2 (P@5=1.0, R@5=1.0).
    assert configs["D"]["mean_precision_at_k"] == pytest.approx(0.9)
    assert configs["D"]["mean_recall_at_k"] == pytest.approx(1.0)
    assert configs["D"]["queries_below_k"] == []
    assert configs["D"]["median_rerank_ms"] == 50.0

    markdown = eval_reranking_s10.render_markdown(report)
    assert "cross-encoder/test" in markdown
    assert "1234.50 ms" in markdown
    assert "Config D: Hybrid + Rerank" in markdown
    assert "B1, B2, B1, B2, B9" in markdown


def test_main_writes_markdown_and_json_outputs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN valid CLI arguments with ``--output-markdown`` and ``--output-json``
    WHEN ``main`` executes with an injected offline runner
    THEN exit code is 0, stdout prints Markdown, and both files are written with valid content.

    :param tmp_path: Temporary directory fixture.
    :param capsys: Pytest stdout/stderr capture fixture.
    """
    md_out = tmp_path / "out" / "report.md"
    json_out = tmp_path / "out" / "report.json"

    async def _stub_runner(
        args: Any,
        golden_queries: list[eval_reranking_s10.GoldenQuery],
    ) -> dict[str, Any]:
        retriever = _FakeRetriever({})
        return await eval_reranking_s10.run_benchmark(
            retriever,
            golden_queries[:1],
            k=args.k,
            runs=args.runs,
            cold_reranker_load_ms=10.0,
            reranker_model="stub/model",
            effective_distance_threshold=0.6,
            effective_max_chunks_per_document=2,
        )

    with patch.object(eval_reranking_s10, "_execute_live_benchmark", side_effect=_stub_runner):
        exit_code = eval_reranking_s10.main(
            [
                "--runs",
                "1",
                "--k",
                "5",
                "--output-markdown",
                str(md_out),
                "--output-json",
                str(json_out),
            ]
        )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    assert "# Retrieval & Reranking Benchmark (A/B/C/D)" in captured.out
    assert md_out.read_text(encoding="utf-8") == captured.out
    parsed_json = json.loads(json_out.read_text(encoding="utf-8"))
    assert parsed_json["metadata"]["reranker_model"] == "stub/model"
    assert len(parsed_json["configs"]) == 4


@pytest.mark.parametrize(
    ("argv", "expected_err"),
    [
        (["--k", "0"], "--k must be >= 1"),
        (["--runs", "0"], "--runs must be >= 1"),
        (["--distance-threshold", "2.5"], "--distance-threshold must be between 0.0 and 2.0"),
        (["--max-chunks-per-document", "0"], "--max-chunks-per-document must be >= 1"),
        (["--golden-set", "nonexistent_file_xyz.json"], "No such file"),
    ],
    ids=["invalid-k", "invalid-runs", "invalid-threshold", "invalid-cap", "missing-golden-set"],
)
def test_main_returns_one_on_invalid_arguments_or_missing_file(
    argv: list[str],
    expected_err: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN out-of-range CLI flags or a missing golden-set path
    WHEN ``main`` runs
    THEN exit code is 1 and stderr reports the validation or file error.

    :param argv: CLI argument list triggering failure.
    :param expected_err: Substring expected in stderr.
    :param capsys: Pytest stdout/stderr capture fixture.
    """
    exit_code = eval_reranking_s10.main(argv)

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert expected_err in captured.err
