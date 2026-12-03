# tests/generation/rag/analysis/test_query_examples.py
"""
Offline unit tests for the ``scripts/query_examples.py`` verification CLI.

Exercises all five query categories, terminal formatting (4-decimal distances,
full single-line content, and optional ``--max-chars`` truncation), ``--output``
persistence, idempotent ``--ingest`` handling (``200`` + ``409``), input validation,
and HTTP/transport failure paths via ``httpx.MockTransport`` without network calls.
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
from scripts import query_examples


def _mock_client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    """Build a synchronous ``httpx.Client`` bound to an offline ``MockTransport``."""
    return httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(handler))


def _search_response(
    request: httpx.Request,
    *,
    results: list[dict[str, Any]] | None = None,
    search_time_ms: int = 10,
) -> httpx.Response:
    """Build a standard ``200 OK`` ``POST /api/v1/search`` mock response from a request."""
    body = json.loads(request.content.decode("utf-8"))
    return httpx.Response(
        200,
        json={
            "query": body["query"],
            "k": body["k"],
            "search_time_ms": search_time_ms,
            "results": results or [],
        },
    )


def _sample_match(content: str, distance: float = 0.23456) -> dict[str, Any]:
    """Build a single ``SearchResult`` dictionary for formatting assertions."""
    return {
        "chunk_id": 101,
        "document_id": 1,
        "chunk_type": "budget_component",
        "content": content,
        "distance": distance,
        "metadata": {},
    }


def test_query_examples_main_runs_five_queries_and_writes_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN a mock POST /api/v1/search endpoint returning ranked matches with long multiline content
    WHEN scripts/query_examples.py main() runs with --k 3 and --output (default --max-chars 0)
    THEN it queries all 5 categories, formats 4-decimal distances and full single-line content, writes the file, and returns 0.

    :param tmp_path: Temporary directory for verifying ``--output`` persistence.
    :param capsys: Pytest stdout/stderr capture fixture.
    """
    seen_payloads: list[dict[str, object]] = []
    long_content = "OAuth 2.0 backend\n" + ("token validation details " * 8)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/search"
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return _search_response(request, results=[_sample_match(long_content)], search_time_ms=42)

    output_file = tmp_path / "nested" / "output_examples_s08.txt"
    with _mock_client(handler) as client:
        exit_code = query_examples.main(
            ["--k", "3", "--output", str(output_file)],
            client=client,
        )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    assert len(seen_payloads) == 5
    assert all(payload["k"] == 3 for payload in seen_payloads)
    assert "1. Known direct component" in captured.out
    assert "5. Very specific technical query" in captured.out
    assert "[chunk_id=101 | distance=0.2346 | type=budget_component]" in captured.out
    # Default --max-chars 0 collapses newlines without truncating chunk content.
    result_line = next(line for line in captured.out.splitlines() if "chunk_id=101" in line)
    preview = result_line.split("] ", maxsplit=1)[1]
    assert "\n" not in preview
    assert preview == " ".join(long_content.split())
    assert output_file.read_text(encoding="utf-8") == captured.out


def test_query_examples_main_truncates_when_max_chars_set(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN a mock POST /api/v1/search endpoint returning long content
    WHEN scripts/query_examples.py main() runs with --max-chars 120
    THEN it truncates each result line to at most 120 characters ending with ``...``.

    :param capsys: Pytest stdout/stderr capture fixture.
    """
    long_content = "OAuth 2.0 backend " + ("token validation details " * 8)

    with _mock_client(
        lambda req: _search_response(req, results=[_sample_match(long_content)])
    ) as client:
        exit_code = query_examples.main(["--max-chars", "120"], client=client)

    captured = capsys.readouterr()
    assert exit_code == 0
    result_line = next(line for line in captured.out.splitlines() if "chunk_id=101" in line)
    preview = result_line.split("] ", maxsplit=1)[1]
    assert len(preview) <= 120
    assert preview.endswith("...")


def test_query_examples_main_handles_empty_results(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN a mock POST /api/v1/search endpoint returning an empty results list
    WHEN scripts/query_examples.py main() runs
    THEN it prints ``(no results)`` for each category and returns 0.

    :param capsys: Pytest stdout/stderr capture fixture.
    """
    with _mock_client(lambda req: _search_response(req)) as client:
        exit_code = query_examples.main([], client=client)

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out.count("(no results)") == 5


def test_query_examples_ingest_treats_conflict_idempotently(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN a sample budgets JSON file where the first budget returns 200 and the second returns 409 Conflict
    WHEN scripts/query_examples.py main() runs with --ingest --budgets-path
    THEN it logs the ingested/skipped summary to stderr, executes all 5 searches, and returns 0.

    :param tmp_path: Temporary directory storing the sample budgets file.
    :param capsys: Pytest stdout/stderr capture fixture.
    """
    budgets_file = tmp_path / "budgets_sample.json"
    budgets_file.write_text(
        json.dumps([{"budget_id": "BUD-1"}, {"budget_id": "BUD-2"}]),
        encoding="utf-8",
    )
    ingest_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/embeddings/ingest":
            body = json.loads(request.content.decode("utf-8"))
            ingest_paths.append(body["source_path"])
            if body["source_path"].endswith("#BUD-1"):
                return httpx.Response(200, json={"document_id": 1, "chunks_created": 3})
            return httpx.Response(
                409,
                json={"detail": "Document already ingested", "document_id": 2},
            )
        return _search_response(request)

    with _mock_client(handler) as client:
        exit_code = query_examples.main(
            ["--ingest", "--budgets-path", str(budgets_file)],
            client=client,
        )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert ingest_paths == [
        "data/samples/budgets_sample.json#BUD-1",
        "data/samples/budgets_sample.json#BUD-2",
    ]
    assert "1 ingested, 1 already present" in captured.err


@pytest.mark.parametrize(
    ("argv", "expected_error"),
    [
        (["--k", "0"], "--k must be between 1 and 50"),
        (["--k", "51"], "--k must be between 1 and 50"),
        (["--max-chars", "-1"], "--max-chars must be >= 0"),
    ],
    ids=["k-too-low", "k-too-high", "negative-max-chars"],
)
def test_query_examples_main_rejects_invalid_cli_args(
    argv: list[str],
    expected_error: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN out-of-range CLI arguments (--k or --max-chars)
    WHEN scripts/query_examples.py main() is invoked
    THEN it prints a clear error to stderr without calling the backend and returns 1.

    :param argv: CLI argument list under test.
    :param expected_error: Expected substring in stderr output.
    :param capsys: Pytest stdout/stderr capture fixture.
    """
    exit_code = query_examples.main(argv)
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert expected_error in captured.err


def test_query_examples_ingest_fails_on_missing_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN --ingest pointing to a non-existent budgets JSON path
    WHEN scripts/query_examples.py main() is invoked
    THEN it writes an error to stderr and returns 1.

    :param tmp_path: Temporary directory without the target file.
    :param capsys: Pytest stdout/stderr capture fixture.
    """
    missing = tmp_path / "does_not_exist.json"
    with _mock_client(lambda _req: httpx.Response(200)) as client:
        exit_code = query_examples.main(
            ["--ingest", "--budgets-path", str(missing)],
            client=client,
        )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "does_not_exist.json" in captured.err


@pytest.mark.parametrize(
    ("status_code", "body", "expected_error"),
    [
        (503, {"detail": "Vector search service unavailable"}, "HTTP 503"),
        (500, "Plain text internal error", "HTTP 500"),
    ],
    ids=["json-error-503", "plain-text-error-500"],
)
def test_query_examples_main_aborts_without_partial_output_on_http_error(
    status_code: int,
    body: dict[str, str] | str,
    expected_error: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN POST /api/v1/search fails on the second query with an HTTP error
    WHEN scripts/query_examples.py main() runs with --output
    THEN it reports the error on stderr, writes no partial output file, and returns 1.

    :param status_code: Failing HTTP status code on the second request.
    :param body: JSON dict or plain-text error body.
    :param expected_error: Expected status substring in stderr.
    :param tmp_path: Temporary directory for verifying no partial file is created.
    :param capsys: Pytest stdout/stderr capture fixture.
    """
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        # Succeed on query 1 and fail on query 2 to verify --output is never written incrementally mid-run.
        if calls == 1:
            return _search_response(request)
        if isinstance(body, dict):
            return httpx.Response(status_code, json=body)
        return httpx.Response(status_code, text=body)

    output_file = tmp_path / "should_not_exist.txt"
    with _mock_client(handler) as client:
        exit_code = query_examples.main(["--output", str(output_file)], client=client)

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert expected_error in captured.err
    assert not output_file.exists()


def test_query_examples_main_handles_transport_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN a connection failure raised by httpx transport
    WHEN scripts/query_examples.py main() runs
    THEN it reports the error on stderr and returns 1.

    :param capsys: Pytest stdout/stderr capture fixture.
    """
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    with _mock_client(handler) as client:
        exit_code = query_examples.main([], client=client)

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Connection refused" in captured.err
