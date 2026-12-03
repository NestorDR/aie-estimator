# scripts/query_examples.py
"""
Standalone verification CLI exercising ``POST /api/v1/search`` across five query categories.

Uses synchronous ``httpx.Client`` so the script runs identically locally
(``uv run python scripts/query_examples.py``) and inside the production Docker
container (``python scripts/query_examples.py --base-url http://estimator:8000``)
without ``asyncio`` event-loop boilerplate or requiring ``backend/data/`` in the image.
"""

# --- Python Standard Library ---
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from typing import Any, Final

# --- Third Party Libraries ---
import httpx

_BACKEND_DIR: Final[Path] = Path(__file__).resolve().parent.parent
_DEFAULT_BASE_URL: Final[str] = "http://127.0.0.1:8000"
_DEFAULT_BUDGETS_PATH: Final[Path] = _BACKEND_DIR / "data" / "samples" / "budgets_sample.json"
_DEFAULT_K: Final[int] = 5
_MIN_K: Final[int] = 1
_MAX_K: Final[int] = 50
_REQUEST_TIMEOUT_SECONDS: Final[float] = 30.0
_DEFAULT_MAX_CHARS: Final[int] = 0
_INGEST_ENDPOINT: Final[str] = "/api/v1/embeddings/ingest"
_SEARCH_ENDPOINT: Final[str] = "/api/v1/search"

QUERY_EXAMPLES: Final[tuple[tuple[str, str], ...]] = (
    (
        "1. Known direct component",
        "OAuth 2.0 authentication backend with JWT session management for finance",
    ),
    (
        "2. Semantic reformulation",
        "secure banking login service with token-based access control and refresh flows",
    ),
    (
        "3. Different domain",
        "mobile application for restaurant table reservations and menu ordering",
    ),
    (
        "4. Ambiguous query",
        "integration with external system",
    ),
    (
        "5. Very specific technical query",
        "HL7 FHIR R4 patient and encounter mapping to hospital EHR",
    ),
)


def _format_error_detail(response: httpx.Response) -> str:
    """
    Extract a concise error detail from an HTTP response without failing on non-JSON bodies.

    :param response: Failed ``httpx.Response`` object.

    :return: Human-readable status and detail summary.
    """
    # FastAPI returns {"detail": ...} JSON, but proxies or unhandled 500s may return plain text/HTML.
    try:
        payload = response.json()
        detail = payload.get("detail", response.text) if isinstance(payload, dict) else response.text
    except ValueError:
        detail = response.text
    snippet = " ".join(str(detail).split())[:200]
    return f"HTTP {response.status_code}: {snippet}"


def _format_query_block(
    category: str,
    query: str,
    payload: dict[str, Any],
    *,
    max_chars: int = _DEFAULT_MAX_CHARS,
) -> str:
    """
    Format one ``POST /api/v1/search`` response payload into a readable terminal block.

    :param category: Evaluation category label for the query.
    :param query: Query string submitted to ``POST /api/v1/search``.
    :param payload: Parsed JSON dictionary from ``POST /api/v1/search``.
    :param max_chars: Maximum characters per result content line (``0`` disables truncation).

    :return: Multi-line formatted block for the query and its top-k matches.
    """
    results = payload.get("results", [])
    search_time_ms = payload.get("search_time_ms", 0)
    lines = [
        "=" * 80,
        category,
        f'Query: "{query}" (k={payload.get("k", len(results))}, {search_time_ms} ms)',
        "-" * 80,
    ]
    if not results:
        lines.append("  (no results)")
        return "\n".join(lines)

    for rank, item in enumerate(results, start=1):
        # Collapse newlines so each ranked match stays on one scannable line; reserve 3 chars for "..." when capped.
        preview = " ".join(str(item["content"]).split())
        if max_chars and len(preview) > max_chars:
            preview = f"{preview[: max_chars - 3].rstrip()}..."
        lines.append(
            f"  {rank}. [chunk_id={item['chunk_id']} | distance={float(item['distance']):.4f} "
            f"| type={item['chunk_type']}] {preview}"
        )
    return "\n".join(lines)


def seed_sample_budgets(client: httpx.Client, budgets_path: Path) -> tuple[int, int]:
    """
    Seed a sample budgets JSON array via ``POST /api/v1/embeddings/ingest``.

    Treats HTTP ``409 Conflict`` responses idempotently so repeated runs against an
    already-populated database succeed without duplicating documents.

    :param client: Configured synchronous ``httpx.Client`` pointing at the backend API.
    :param budgets_path: Path to a JSON file containing a list of ``HistoricalBudget`` objects.

    :return: Tuple ``(ingested_count, skipped_count)``.
    :raises FileNotFoundError: If ``budgets_path`` does not exist.
    :raises ValueError: If the JSON payload is not a list of budget dicts.
    :raises RuntimeError: If the ingest endpoint returns a non-200/non-409 status.
    """
    raw = json.loads(budgets_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not all(isinstance(item, dict) for item in raw):
        raise ValueError(f"Expected a JSON array of budget objects in {budgets_path}")

    ingested = 0
    skipped = 0
    for idx, budget in enumerate(raw, start=1):
        # Deterministic source_path keyed by budget_id makes repeated --ingest runs idempotent across 409 Conflict.
        budget_id = str(budget.get("budget_id", f"index-{idx}"))
        source_path = f"data/samples/{budgets_path.name}#{budget_id}"
        response = client.post(
            _INGEST_ENDPOINT,
            json={
                "source_path": source_path,
                "document_type": "historical_budget",
                "strategy": "structural",
                "content": budget,
            },
        )
        if response.status_code == 200:
            ingested += 1
        elif response.status_code == 409:
            skipped += 1
        else:
            raise RuntimeError(
                f"Failed to ingest {source_path} ({_format_error_detail(response)})"
            )
    return ingested, skipped


def run_query_examples(
    client: httpx.Client,
    *,
    k: int = _DEFAULT_K,
    max_chars: int = _DEFAULT_MAX_CHARS,
) -> str:
    """
    Execute all five representative queries against ``POST /api/v1/search`` and format the report.

    Buffers the entire report before returning so callers never write partial output files
    if a mid-run HTTP error occurs.

    :param client: Configured synchronous ``httpx.Client`` pointing at the backend API.
    :param k: Number of nearest neighbors to request per query (``1..50``).
    :param max_chars: Maximum characters per result content line (``0`` disables truncation).

    :return: Complete formatted plain-text report.
    :raises RuntimeError: If ``POST /api/v1/search`` returns a non-200 status.
    """
    blocks: list[str] = []
    for category, query in QUERY_EXAMPLES:
        response = client.post(_SEARCH_ENDPOINT, json={"query": query, "k": k})
        if response.status_code != 200:
            raise RuntimeError(f"Search failed for {category!r} ({_format_error_detail(response)})")
        blocks.append(_format_query_block(category, query, response.json(), max_chars=max_chars))
    return "\n\n".join(blocks) + "\n"


def main(argv: list[str] | None = None, *, client: httpx.Client | None = None) -> int:
    """
    CLI entrypoint running the five semantic search verification queries.

    :param argv: Optional CLI argument list (defaults to ``sys.argv[1:]``).
    :param client: Optional pre-configured ``httpx.Client`` for offline testing.

    :return: Exit code ``0`` on success, ``1`` on validation, file, or HTTP failure.
    """
    parser = argparse.ArgumentParser(
        prog="python scripts/query_examples.py",
        description="Run five representative semantic search queries against POST /api/v1/search.",
    )
    parser.add_argument(
        "--base-url",
        default=_DEFAULT_BASE_URL,
        help=f"FastAPI backend base URL (default: {_DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=_DEFAULT_K,
        help=f"Top-k results per query ({_MIN_K}..{_MAX_K}, default: {_DEFAULT_K}).",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=_DEFAULT_MAX_CHARS,
        help="Max characters per result content line (0 = full content, default: 0).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write the formatted report (UTF-8).",
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Idempotently seed sample budgets via POST /api/v1/embeddings/ingest before searching.",
    )
    parser.add_argument(
        "--budgets-path",
        type=Path,
        default=_DEFAULT_BUDGETS_PATH,
        help="Sample budgets JSON array path used with --ingest.",
    )
    args = parser.parse_args(argv)
    if not (_MIN_K <= args.k <= _MAX_K):
        print(f"Error: --k must be between {_MIN_K} and {_MAX_K} (got {args.k}).", file=sys.stderr)
        return 1
    if args.max_chars < 0:
        print(f"Error: --max-chars must be >= 0 (got {args.max_chars}).", file=sys.stderr)
        return 1

    # nullcontext preserves caller ownership of injected test clients while still closing CLI-created clients on exit.
    client_ctx = (
        nullcontext(client)
        if client is not None
        else httpx.Client(base_url=args.base_url.rstrip("/"), timeout=_REQUEST_TIMEOUT_SECONDS)
    )
    try:
        with client_ctx as active_client:
            if args.ingest:
                ingested, skipped = seed_sample_budgets(active_client, args.budgets_path)
                print(
                    f"Seeded {args.budgets_path.name}: {ingested} ingested, {skipped} already present.",
                    file=sys.stderr,
                )
            report = run_query_examples(active_client, k=args.k, max_chars=args.max_chars)
    except (FileNotFoundError, ValueError, RuntimeError, httpx.HTTPError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    # Write --output only after all 5 queries succeed so failures never leave a truncated file on disk.
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")

    print(report, end="")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
