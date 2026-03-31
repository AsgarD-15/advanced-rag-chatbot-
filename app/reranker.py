"""Cross-encoder re-ranking for retrieved chunks.

Uses a sentence-transformers CrossEncoder model to score each
(query, chunk) pair and re-order results by relevance.  Falls back
gracefully to pass-through ordering when the model is unavailable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

from app.config import settings

logger = logging.getLogger(__name__)


@dataclass
class RerankResult:
    """A chunk with its cross-encoder relevance score."""

    text: str
    original_score: float
    rerank_score: float
    metadata: dict


class Reranker:
    """Cross-encoder re-ranker with graceful fallback.

    On first use the model is loaded lazily so startup stays fast.
    If the model cannot be loaded (e.g. missing dependency or no GPU),
    :meth:`rerank` returns results in their original order.
    """

    def __init__(self, model_name: str = settings.reranker_model) -> None:
        self._model_name = model_name
        self._model = None
        self._available: Optional[bool] = None  # tri-state: unknown / yes / no

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def rerank(
        self,
        query: str,
        documents: List[dict],
        top_k: int = settings.top_k_reranked,
    ) -> List[RerankResult]:
        """Score and re-rank *documents* for *query*.

        Parameters
        ----------
        query:
            The user question.
        documents:
            List of dicts each containing at least ``"text"``, ``"score"``,
            and ``"metadata"`` keys (as returned by the vector store).
        top_k:
            Number of top results to return after re-ranking.

        Returns
        -------
        List of :class:`RerankResult` sorted by descending rerank score,
        truncated to *top_k*.
        """
        if not documents:
            return []

        model = self._load_model()
        if model is None:
            logger.info("Re-ranker unavailable; returning original order.")
            return self._passthrough(documents, top_k)

        pairs = [[query, doc["text"]] for doc in documents]
        scores = model.predict(pairs)

        results = [
            RerankResult(
                text=doc["text"],
                original_score=doc.get("score", 0.0),
                rerank_score=float(score),
                metadata=doc.get("metadata", {}),
            )
            for doc, score in zip(documents, scores)
        ]
        results.sort(key=lambda r: r.rerank_score, reverse=True)
        return results[:top_k]

    @property
    def is_available(self) -> bool:
        """Check whether the cross-encoder model can be loaded."""
        if self._available is None:
            self._load_model()
        return bool(self._available)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _load_model(self):
        if self._available is True:
            return self._model
        if self._available is False:
            return None

        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self._model_name)
            self._available = True
            logger.info("Cross-encoder model loaded: %s", self._model_name)
            return self._model
        except Exception as exc:
            logger.warning("Could not load cross-encoder model: %s", exc)
            self._available = False
            return None

    @staticmethod
    def _passthrough(documents: List[dict], top_k: int) -> List[RerankResult]:
        return [
            RerankResult(
                text=doc["text"],
                original_score=doc.get("score", 0.0),
                rerank_score=doc.get("score", 0.0),
                metadata=doc.get("metadata", {}),
            )
            for doc in documents[:top_k]
        ]
