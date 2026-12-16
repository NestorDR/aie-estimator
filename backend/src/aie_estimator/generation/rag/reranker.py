# src/aie_estimator/generation/rag/reranker.py
"""
Lazy, thread-safe local cross-encoder reranker wrapper over ``sentence_transformers``.

Deferring the ``sentence_transformers`` (and ``torch``) import and model load until the
first non-empty ``score`` call keeps FastAPI startup, non-rerank requests, and offline
``pytest`` runs free of heavy ML initialization while serializing concurrent cold loads
with ``threading.Lock``.
"""

# --- Python Standard Library ---
import threading
import time
from typing import Any, Final, Protocol

# --- Third Party Libraries ---
import structlog

# --- App modules ---
from aie_estimator.settings import DEFAULT_RERANKER_MODEL

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger(__name__)


class Reranker(Protocol):
    """Minimal scoring contract required by ``SemanticRetriever`` and pre-flight scripts."""

    def score(self, query: str, documents: list[str]) -> list[float]:
        """
        Compute relevance scores for ``documents`` paired with ``query`` in input order.

        :param query: Natural-language query text.
        :param documents: Candidate document strings to score against ``query``.

        :return: Relevance scores aligned one-to-one with ``documents``.
        """
        ...


class CrossEncoderReranker:
    """Thread-safe lazy wrapper around ``sentence_transformers.CrossEncoder``."""

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL) -> None:
        """
        Configure the reranker with a HuggingFace cross-encoder identifier without loading weights.

        :param model_name: Cross-encoder model name or local checkpoint path.
        """
        self.model_name: Final[str] = model_name
        self._model: Any = None
        self._load_lock: Final[threading.Lock] = threading.Lock()

    def _ensure_loaded(self) -> Any:
        """
        Load and cache the underlying ``CrossEncoder`` once using double-checked locking.

        :return: Loaded ``sentence_transformers.CrossEncoder`` instance.
        """
        # Double-checked locking: skip acquiring the lock on the hot path once loaded,
        # then re-check inside the lock so two concurrent first requests do not load twice.
        if self._model is not None:
            return self._model
        with self._load_lock:
            # Re-check inside the lock so threads queued behind the cold load reuse the cached model.
            if self._model is not None:
                return self._model
            started_at = time.perf_counter()
            # Defer importing sentence_transformers (and torch) until a live rerank runs.
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(self.model_name)
            load_ms = int((time.perf_counter() - started_at) * 1000)
            # Assign after construction succeeds so a failed download leaves _model=None for future retries.
            self._model = model
            log.info("reranker_load_completed", model=self.model_name, load_ms=load_ms)
            return self._model

    def score(self, query: str, documents: list[str]) -> list[float]:
        """
        Score each candidate document against ``query`` and return floats in input order.

        :param query: Search query text.
        :param documents: Candidate chunk texts to pair with ``query``.

        :return: Cross-encoder relevance scores (empty list when ``documents`` is empty).
        """
        if not documents:
            return []

        model = self._ensure_loaded()
        started_at = time.perf_counter()
        # Cross-encoders read each (query, document) pair together and return a raw relevance number
        # (not a 0..1 probability: higher means more relevant, e.g., -11.4 irrelevant vs. +8.9 relevant).
        pairs = [(query, document) for document in documents]
        raw_scores = model.predict(pairs)
        # Convert NumPy/PyTorch scalar values (e.g., numpy.float32) to native Python floats for Pydantic/JSON serialization.
        scores = [float(value) for value in raw_scores]
        score_ms = int((time.perf_counter() - started_at) * 1000)
        log.info(
            "reranker_score_completed",
            model=self.model_name,
            pairs=len(pairs),
            score_ms=score_ms,
        )
        return scores
