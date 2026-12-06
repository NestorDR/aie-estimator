# scripts/eval_hybrid_search.py
"""
Standalone verification CLI comparing ``vector`` vs. ``hybrid`` search side-by-side.

Uses synchronous ``httpx.Client`` against ``POST /api/v1/search`` across exact
technical acronyms/identifiers and semantic paraphrase queries, printing cosine
``distance``, RRF ``score``, and rank-delta highlights without modifying
``scripts/query_examples.py`` or ``output_examples_s08.txt``.
"""

# --- Python Standard Library ---
import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
from typing import Any, Final

# --- Third Party Libraries ---
import httpx

_DEFAULT_BASE_URL: Final[str] = "http://127.0.0.1:8000"
_DEFAULT_K: Final[int] = 5
_MIN_K: Final[int] = 1
_MAX_K: Final[int] = 50
_REQUEST_TIMEOUT_SECONDS: Final[float] = 30.0
_SEARCH_ENDPOINT: Final[str] = "/api/v1/search"

EVAL_QUERIES: Final[tuple[tuple[str, str], ...]] = (
    (
        "1. Exact technical protocol (HL7 FHIR R4)",
        "HL7 FHIR R4 patient and encounter mapping to hospital EHR",
    ),
    (
        "2. Exact regulatory and auth acronyms (PSD2 / OAuth / JWT)",
        "PSD2 OAuth 2.0 JWT banking consent API",
    ),
    (
        "3. Exact industrial protocol (SCADA)",
        "SCADA telemetry ingestion and anomaly alerting",
    ),
    (
        "4. Exact component identifier (AUTH-001)",
        "AUTH-001",
    ),
    (
        "5. Semantic paraphrase (banking login)",
        "secure banking login service with token-based access control and refresh flows",
    ),
    (
        "6. Semantic paraphrase (restaurant mobile app)",
        "mobile application for restaurant table reservations and menu ordering",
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


def _format_comparison_block(
    category: str,
    query: str,
    vector_payload: dict[str, Any],
    hybrid_payload: dict[str, Any],
) -> str:
    """
    Format side-by-side ``vector`` and ``hybrid`` search results with rank deltas.

    :param category: Evaluation category label for the query.
    :param query: Query string submitted to ``POST /api/v1/search``.
    :param vector_payload: Parsed JSON response for ``mode="vector"``.
    :param hybrid_payload: Parsed JSON response for ``mode="hybrid"``.

    :return: Multi-line side-by-side comparison block.
    """
    vector_results = vector_payload.get("results", [])
    requested_k = vector_payload.get("k", hybrid_payload.get("k", len(vector_results)))
    vector_ranks = {int(item["chunk_id"]): rank for rank, item in enumerate(vector_results, start=1)}
    lines = [
        "=" * 80,
        category,
        f'Query: "{query}" (k={requested_k})',
        "-" * 80,
    ]

    for mode, payload, compare_ranks in (
        ("vector", vector_payload, None),
        ("hybrid", hybrid_payload, vector_ranks),
    ):
        results = payload.get("results", [])
        lines.append(f"[{mode}] ({payload.get('search_time_ms', 0)} ms)")
        if not results:
            lines.append("  (no results)")
            continue
        for rank, item in enumerate(results, start=1):
            chunk_id = int(item["chunk_id"])
            dist = "none" if item.get("distance") is None else f"{float(item['distance']):.4f}"
            score = "none" if item.get("score") is None else f"{float(item['score']):.6f}"
            delta_part = ""
            if compare_ranks is not None:
                shift = compare_ranks[chunk_id] - rank if chunk_id in compare_ranks else None
                delta = "NEW" if shift is None else (f"{shift:+d}" if shift != 0 else "0")
                delta_part = f" | delta={delta}"
            # Collapse newlines so each ranked match stays on one scannable line without truncating content.
            preview = " ".join(str(item["content"]).split())
            lines.append(
                f"  {rank}. [chunk_id={chunk_id} | distance={dist} | score={score}{delta_part} | type={item['chunk_type']}] {preview}"
            )

    return "\n".join(lines)


def run_hybrid_evaluation(
    client: httpx.Client,
    *,
    k: int = _DEFAULT_K,
) -> str:
    """
    Execute every evaluation query in both ``vector`` and ``hybrid`` modes and format the report.

    Buffers the complete report before returning so callers never write partial output files
    when a mid-run HTTP error occurs.

    :param client: Configured synchronous ``httpx.Client`` pointing at the backend API.
    :param k: Number of matches to request per mode (``1..50``).

    :return: Complete formatted plain-text comparison report.
    :raises RuntimeError: If ``POST /api/v1/search`` returns a non-200 status.
    """
    blocks: list[str] = []
    for category, query in EVAL_QUERIES:
        payloads: dict[str, dict[str, Any]] = {}
        for mode in ("vector", "hybrid"):
            response = client.post(_SEARCH_ENDPOINT, json={"query": query, "k": k, "mode": mode})
            if response.status_code != 200:
                raise RuntimeError(
                    f"Search failed for {category!r} in mode={mode!r} ({_format_error_detail(response)})"
                )
            payloads[mode] = response.json()
        blocks.append(
            _format_comparison_block(
                category,
                query,
                payloads["vector"],
                payloads["hybrid"],
            )
        )
    return "\n\n".join(blocks) + "\n"


def main(argv: list[str] | None = None, *, client: httpx.Client | None = None) -> int:
    """
    CLI entrypoint comparing pure vector and hybrid search results side-by-side.

    :param argv: Optional CLI argument list (defaults to ``sys.argv[1:]``).
    :param client: Optional pre-configured ``httpx.Client`` for offline testing.

    :return: Exit code ``0`` on success, ``1`` on validation or HTTP failure.
    """
    parser = argparse.ArgumentParser(
        prog="python scripts/eval_hybrid_search.py",
        description="Compare vector vs. hybrid search results side-by-side via POST /api/v1/search.",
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
        help=f"Top-k results per mode ({_MIN_K}..{_MAX_K}, default: {_DEFAULT_K}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write the formatted comparison report (UTF-8).",
    )
    args = parser.parse_args(argv)
    if not (_MIN_K <= args.k <= _MAX_K):
        print(f"Error: --k must be between {_MIN_K} and {_MAX_K} (got {args.k}).", file=sys.stderr)
        return 1

    # nullcontext preserves caller ownership of injected test clients while still closing CLI-created clients on exit.
    client_ctx = (
        nullcontext(client)
        if client is not None
        else httpx.Client(base_url=args.base_url.rstrip("/"), timeout=_REQUEST_TIMEOUT_SECONDS)
    )
    try:
        with client_ctx as active_client:
            report = run_hybrid_evaluation(active_client, k=args.k)
    except (ValueError, RuntimeError, httpx.HTTPError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    # Write --output only after every query succeeds so failures never leave partial files on disk.
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")

    print(report, end="")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
