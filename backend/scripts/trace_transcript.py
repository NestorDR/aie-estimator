# scripts/trace_transcript.py
"""
Standalone read-only CLI that executes a live two-step RAG trace on a raw meeting transcript.

Step 1 embeds the full transcript via ``OpenAIEmbedder.embed_one`` and summarizes the vector
(model, token/character counts, dimensionality, L2 norm, and boundary components). Step 2 posts
the same raw transcript to ``POST /api/v1/search`` in both ``vector`` and ``hybrid`` modes,
printing the raw JSON responses so diagnostic traces are reproducible without modifying
application source code.
"""

# --- Python Standard Library ---
import argparse
import asyncio
from contextlib import nullcontext
import json
import math
from pathlib import Path
import sys
from typing import Any, Final

# --- Third Party Libraries ---
import httpx
from openai import AsyncOpenAI

# --- App modules ---
from aie_estimator.generation.rag.embedding.embedder import OpenAIEmbedder
from aie_estimator.generation.rag.embedding.tokenizer import count_tokens
from aie_estimator.settings import get_settings

_DEFAULT_BASE_URL: Final[str] = "http://127.0.0.1:8000"
_DEFAULT_TRANSCRIPT: Final[Path] = Path("../examples/transcripts/02_ambiguous.txt")
_DEFAULT_K: Final[int] = 5
_MIN_K: Final[int] = 1
_MAX_K: Final[int] = 50
_REQUEST_TIMEOUT_SECONDS: Final[float] = 30.0
_SEARCH_ENDPOINT: Final[str] = "/api/v1/search"
_SEARCH_MODES: Final[tuple[str, ...]] = ("vector", "hybrid")


def _format_error_detail(response: httpx.Response) -> str:
    """
    Extract a concise error detail from a failed HTTP response without failing on non-JSON bodies.

    :param response: Failed ``httpx.Response`` object.

    :return: Human-readable status code and truncated detail snippet.
    """
    try:
        payload = response.json()
        detail = payload.get("detail", response.text) if isinstance(payload, dict) else response.text
    except ValueError:
        detail = response.text
    snippet = " ".join(str(detail).split())[:200]
    return f"HTTP {response.status_code}: {snippet}"


async def _embed_transcript(text: str) -> dict[str, Any]:
    """
    Embed the full transcript using ``OpenAIEmbedder.embed_one`` and summarize the resulting vector.

    :param text: Raw meeting transcript text.

    :return: Dictionary containing model metadata, text statistics, L2 norm, and boundary components.
    :raises RuntimeError: If ``OPENAI_API_KEY`` is not configured.
    """
    settings = get_settings()
    if settings.openai_api_key is None or not settings.openai_api_key.get_secret_value():
        raise RuntimeError("OPENAI_API_KEY is not configured in settings.")

    async with AsyncOpenAI(
        api_key=settings.openai_api_key.get_secret_value(),
        max_retries=0,
    ) as openai_client:
        embedder = OpenAIEmbedder(openai_client)
        vector = await embedder.embed_one(text)

    l2_norm = math.sqrt(sum(component * component for component in vector))
    return {
        "model": settings.embedding_model,
        "char_count": len(text),
        "word_count": len(text.split()),
        "line_count": len(text.splitlines()),
        "token_count": count_tokens(text, settings.embedding_model),
        "dimensions": len(vector),
        "l2_norm": round(l2_norm, 6),
        "first_component": vector[0],
        "last_component": vector[-1],
        "first_5_components": vector[:5],
        "last_5_components": vector[-5:],
    }


def _search_transcript(client: httpx.Client, text: str, *, k: int, mode: str) -> dict[str, Any]:
    """
    Submit the raw transcript to ``POST /api/v1/search`` in the requested retrieval mode.

    :param client: Configured synchronous ``httpx.Client`` pointing at the backend API.
    :param text: Raw transcript text sent as the ``query`` field.
    :param k: Number of top chunks to retrieve.
    :param mode: Retrieval strategy (``"vector"`` or ``"hybrid"``).

    :return: Raw parsed JSON response dictionary returned by ``POST /api/v1/search``.
    :raises RuntimeError: If the endpoint returns a non-200 HTTP status.
    """
    response = client.post(_SEARCH_ENDPOINT, json={"query": text, "k": k, "mode": mode})
    if response.status_code != 200:
        raise RuntimeError(
            f"Search failed in mode={mode!r} ({_format_error_detail(response)})"
        )
    return dict(response.json())


def run_trace(
    transcript_path: Path,
    client: httpx.Client,
    *,
    k: int = _DEFAULT_K,
) -> dict[str, Any]:
    """
    Execute Step 1 (full-transcript embedding) and Step 2 (vector and hybrid top-k search).

    :param transcript_path: Path to the raw transcript file.
    :param client: Configured synchronous ``httpx.Client`` pointing at the backend API.
    :param k: Number of top chunks to retrieve per search mode.

    :return: Structured dictionary containing transcript metadata, embedding summary, and raw search payloads.
    :raises FileNotFoundError: If ``transcript_path`` does not exist.
    :raises RuntimeError: If embedding or search requests fail.
    """
    if not transcript_path.is_file():
        raise FileNotFoundError(f"Transcript file not found: {transcript_path}")

    raw_bytes = transcript_path.read_bytes()
    text = raw_bytes.decode("utf-8")
    embedding_summary = asyncio.run(_embed_transcript(text))
    search_results = {
        mode: _search_transcript(client, text, k=k, mode=mode)
        for mode in _SEARCH_MODES
    }
    return {
        "transcript_path": transcript_path.as_posix(),
        "byte_count": len(raw_bytes),
        "step1_embedding": embedding_summary,
        "step2_search_vector": search_results["vector"],
        "step2_search_hybrid": search_results["hybrid"],
    }


def main(argv: list[str] | None = None, *, client: httpx.Client | None = None) -> int:
    """
    CLI entrypoint for executing a reproducible live RAG trace on a raw transcript.

    :param argv: Optional CLI argument list (defaults to ``sys.argv[1:]``).
    :param client: Optional pre-configured ``httpx.Client`` for offline testing.

    :return: Exit code ``0`` on success, ``1`` on validation, file, or HTTP failure.
    """
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        prog="python scripts/trace_transcript.py",
        description="Embed a raw transcript and run vector + hybrid top-k search via POST /api/v1/search.",
    )
    parser.add_argument(
        "--transcript",
        type=Path,
        default=_DEFAULT_TRANSCRIPT,
        help=f"Path to raw transcript file (default: {_DEFAULT_TRANSCRIPT.as_posix()}).",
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
        help="Optional UTF-8 JSON file path to save the trace output.",
    )
    args = parser.parse_args(argv)
    if not (_MIN_K <= args.k <= _MAX_K):
        print(f"Error: --k must be between {_MIN_K} and {_MAX_K} (got {args.k}).", file=sys.stderr)
        return 1

    client_ctx = (
        nullcontext(client)
        if client is not None
        else httpx.Client(base_url=args.base_url.rstrip("/"), timeout=_REQUEST_TIMEOUT_SECONDS)
    )
    try:
        with client_ctx as active_client:
            trace = run_trace(args.transcript, active_client, k=args.k)
    except (FileNotFoundError, ValueError, RuntimeError, httpx.HTTPError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    rendered = json.dumps(trace, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")

    print(rendered, end="")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
