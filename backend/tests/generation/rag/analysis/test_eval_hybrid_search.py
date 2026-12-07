# tests/generation/rag/analysis/test_eval_hybrid_search.py
"""
Offline unit tests for the ``scripts/eval_hybrid_search.py`` side-by-side comparison CLI.

Exercises dual-mode ``vector`` vs. ``hybrid`` requests, rank-delta formatting
(promoted, unchanged, demoted, and ``NEW`` FTS-only matches with ``distance=None``),
full single-line content collapsing, ``--output`` persistence, CLI argument guards,
and HTTP/transport failure paths via ``httpx.MockTransport``.
"""

# --- Python Standard Library ---
from collections.abc import Callable
import json
from pathlib import Path
from typing import Any

# --- Third Party Libraries ---
import httpx
import pytest

# --- App modules ---
from scripts import eval_hybrid_search


def _mock_client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    """Build a synchronous ``httpx.Client`` bound to an offline ``MockTransport``."""
    return httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(handler))


def _sample_match(
    *,
    chunk_id: int,
    content: str,
    distance: float | None,
    score: float | None = None,
) -> dict[str, Any]:
    """Build a single ``SearchResult`` dictionary for side-by-side formatting assertions."""
    return {
        "chunk_id": chunk_id,
        "document_id": 1,
        "chunk_type": "budget_component",
        "content": content,
        "distance": distance,
        "score": score,
        "metadata": {},
    }


def _search_response(
    request: httpx.Request,
    *,
    results: list[dict[str, Any]] | None = None,
    search_time_ms: int = 12,
) -> httpx.Response:
    """Build a standard ``200 OK`` ``POST /api/v1/search`` mock response from a request."""
    body = json.loads(request.content.decode("utf-8"))
    return httpx.Response(
        200,
        json={
            "query": body["query"],
            "k": body["k"],
            "mode": body.get("mode", "vector"),
            "search_time_ms": search_time_ms,
            "results": results or [],
        },
    )


def test_eval_hybrid_search_compares_modes_computes_rank_deltas_and_writes_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN a mock POST /api/v1/search endpoint returning distinct rankings for vector vs. hybrid
    WHEN scripts/eval_hybrid_search.py main() runs with --k 3 and --output
    THEN it queries both modes per evaluation query, renders distance/score/deltas (including FTS-only distance=None),
         writes the complete report to --output, and returns 0.

    :param tmp_path: Temporary directory for verifying ``--output`` persistence.
    :param capsys: Pytest stdout/stderr capture fixture.
    """
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/search"
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        if payload["mode"] == "vector":
            return _search_response(
                request,
                results=[
                    _sample_match(chunk_id=101, content="Generic healthcare summary", distance=0.2105),
                    _sample_match(chunk_id=202, content="HL7 FHIR R4 adapter", distance=0.3512),
                ],
                search_time_ms=11,
            )
        return _search_response(
            request,
            results=[
                _sample_match(chunk_id=202, content="HL7 FHIR R4 adapter", distance=0.3512, score=0.032002),
                _sample_match(chunk_id=303, content="Exact FTS-only FHIR R4 hit", distance=None, score=0.016129),
                _sample_match(chunk_id=101, content="Generic healthcare summary", distance=0.2105, score=0.016393),
            ],
            search_time_ms=14,
        )

    output_file = tmp_path / "reports" / "hybrid_eval_s08.txt"
    with _mock_client(handler) as client:
        exit_code = eval_hybrid_search.main(["--k", "3", "--output", str(output_file)], client=client)

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    assert len(seen_payloads) == len(eval_hybrid_search.EVAL_QUERIES) * 2
    assert all(p["k"] == 3 for p in seen_payloads)
    assert [p["mode"] for p in seen_payloads[:2]] == ["vector", "hybrid"]
    assert "[chunk_id=101 | distance=0.2105 | score=none | type=budget_component]" in captured.out
    assert "[chunk_id=202 | distance=0.3512 | score=0.032002 | delta=+1 | type=budget_component]" in captured.out
    assert "[chunk_id=303 | distance=none | score=0.016129 | delta=NEW | type=budget_component]" in captured.out
    assert "[chunk_id=101 | distance=0.2105 | score=0.016393 | delta=-2 | type=budget_component]" in captured.out
    assert output_file.read_text(encoding="utf-8") == captured.out


def test_eval_hybrid_search_collapses_multiline_content_without_truncation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN long multiline chunk content
    WHEN scripts/eval_hybrid_search.py main() runs
    THEN content is collapsed to a single line without truncation.

    :param capsys: Pytest stdout/stderr capture fixture.
    """
    long_content = "HL7 FHIR R4\n" + ("patient encounter mapping details " * 6)

    with _mock_client(
        lambda req: _search_response(
            req,
            results=[_sample_match(chunk_id=101, content=long_content, distance=0.1, score=0.016)],
        )
    ) as client:
        exit_code = eval_hybrid_search.main([], client=client)

    captured = capsys.readouterr()
    assert exit_code == 0
    result_line = next(line for line in captured.out.splitlines() if "chunk_id=101" in line)
    preview = result_line.split("] ", maxsplit=1)[1]
    assert "\n" not in preview
    assert preview == " ".join(long_content.split())


def test_eval_hybrid_search_handles_empty_results(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN a mock endpoint returning empty results for both vector and hybrid modes
    WHEN scripts/eval_hybrid_search.py main() runs
    THEN it prints '(no results)' for each mode block and returns 0.

    :param capsys: Pytest stdout/stderr capture fixture.
    """
    with _mock_client(lambda req: _search_response(req)) as client:
        exit_code = eval_hybrid_search.main([], client=client)

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out.count("(no results)") == len(eval_hybrid_search.EVAL_QUERIES) * 2


@pytest.mark.parametrize(
    ("argv", "expected_error"),
    [
        (["--k", "0"], "--k must be between 1 and 50"),
        (["--k", "51"], "--k must be between 1 and 50"),
    ],
    ids=["k-too-low", "k-too-high"],
)
def test_eval_hybrid_search_rejects_invalid_cli_args(
    argv: list[str],
    expected_error: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN out-of-range --k CLI arguments
    WHEN scripts/eval_hybrid_search.py main() is invoked
    THEN it prints a clear error to stderr without calling the backend and returns 1.

    :param argv: CLI argument list under test.
    :param expected_error: Expected substring in stderr output.
    :param capsys: Pytest stdout/stderr capture fixture.
    """
    exit_code = eval_hybrid_search.main(argv)
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert expected_error in captured.err


@pytest.mark.parametrize(
    ("status_code", "body", "expected_error"),
    [
        (503, {"detail": "Database service unavailable"}, "HTTP 503"),
        (500, "Plain text internal error", "HTTP 500"),
    ],
    ids=["json-error-503", "plain-text-error-500"],
)
def test_eval_hybrid_search_aborts_without_partial_output_on_http_error(
    status_code: int,
    body: dict[str, str] | str,
    expected_error: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN POST /api/v1/search fails mid-run on the hybrid request
    WHEN scripts/eval_hybrid_search.py main() runs with --output
    THEN it writes the error to stderr, leaves no partial output file, and returns 1.

    :param status_code: Failing HTTP status code.
    :param body: JSON dict or plain-text error body.
    :param expected_error: Expected status substring in stderr.
    :param tmp_path: Temporary directory for verifying no partial file is written.
    :param capsys: Pytest stdout/stderr capture fixture.
    """
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _search_response(request)
        if isinstance(body, dict):
            return httpx.Response(status_code, json=body)
        return httpx.Response(status_code, text=body)

    output_file = tmp_path / "should_not_exist.txt"
    with _mock_client(handler) as client:
        exit_code = eval_hybrid_search.main(["--output", str(output_file)], client=client)

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert expected_error in captured.err
    assert not output_file.exists()


def test_eval_hybrid_search_handles_transport_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN a connection failure raised by httpx transport
    WHEN scripts/eval_hybrid_search.py main() runs
    THEN it writes the error to stderr and returns 1.

    :param capsys: Pytest stdout/stderr capture fixture.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    with _mock_client(handler) as client:
        exit_code = eval_hybrid_search.main([], client=client)

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Connection refused" in captured.err
