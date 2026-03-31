"""Embedding service with LRU caching.

Wraps the OpenAI embeddings API and caches results to reduce latency and
API cost for repeated queries or duplicate chunks.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import List

from openai import OpenAI

from app.config import settings


class EmbeddingService:
    """Generate and cache text embeddings via OpenAI."""

    def __init__(
        self,
        model: str = settings.openai_embedding_model,
        dimensions: int = settings.openai_embedding_dimensions,
        cache_maxsize: int = settings.embedding_cache_maxsize,
    ) -> None:
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = model
        self.dimensions = dimensions
        # Build a bounded cache keyed on content hash.
        self._cache: dict[str, List[float]] = {}
        self._cache_maxsize = cache_maxsize

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed_text(self, text: str) -> List[float]:
        """Return the embedding vector for *text*, using cache when possible."""
        key = self._cache_key(text)
        if key in self._cache:
            return self._cache[key]

        vector = self._call_api(text)
        self._put_cache(key, vector)
        return vector

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of texts, hitting the cache for duplicates.

        Texts already cached are served from memory; only novel texts make
        an API call (in a single batched request for efficiency).
        """
        results: List[List[float] | None] = [None] * len(texts)
        uncached_indices: List[int] = []
        uncached_texts: List[str] = []

        for i, text in enumerate(texts):
            key = self._cache_key(text)
            if key in self._cache:
                results[i] = self._cache[key]
            else:
                uncached_indices.append(i)
                uncached_texts.append(text)

        if uncached_texts:
            new_vectors = self._call_api_batch(uncached_texts)
            for idx, vec in zip(uncached_indices, new_vectors):
                results[idx] = vec
                self._put_cache(self._cache_key(texts[idx]), vec)

        return results  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _cache_key(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    def _put_cache(self, key: str, vector: List[float]) -> None:
        if len(self._cache) >= self._cache_maxsize:
            # Evict oldest entry (FIFO approximation).
            oldest = next(iter(self._cache))
            del self._cache[oldest]
        self._cache[key] = vector

    def _call_api(self, text: str) -> List[float]:
        response = self.client.embeddings.create(
            input=[text],
            model=self.model,
            dimensions=self.dimensions,
        )
        return response.data[0].embedding

    def _call_api_batch(self, texts: List[str]) -> List[List[float]]:
        response = self.client.embeddings.create(
            input=texts,
            model=self.model,
            dimensions=self.dimensions,
        )
        # OpenAI returns embeddings in the same order as input.
        return [item.embedding for item in response.data]
