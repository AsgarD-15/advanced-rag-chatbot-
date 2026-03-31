"""Qdrant vector store wrapper with hybrid search (BM25 + vector).

Provides a clean interface for:
- Creating / deleting collections
- Adding documents with metadata
- Pure vector search
- Hybrid search via Reciprocal Rank Fusion of BM25 and dense vectors
- Document update and deletion by ID
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
    Filter,
    FieldCondition,
    MatchValue,
)
from rank_bm25 import BM25Okapi

from app.config import settings
from app.embeddings import EmbeddingService


# ------------------------------------------------------------------
# Data model
# ------------------------------------------------------------------

@dataclass
class SearchResult:
    """A single search hit."""

    id: str
    text: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------
# BM25 index (in-memory keyword search companion)
# ------------------------------------------------------------------

class BM25Index:
    """Lightweight in-memory BM25 index over stored documents."""

    def __init__(self) -> None:
        self._corpus_tokens: List[List[str]] = []
        self._doc_ids: List[str] = []
        self._doc_texts: List[str] = []
        self._index: Optional[BM25Okapi] = None

    def add(self, doc_id: str, text: str) -> None:
        tokens = text.lower().split()
        self._corpus_tokens.append(tokens)
        self._doc_ids.append(doc_id)
        self._doc_texts.append(text)
        self._index = None  # invalidate; rebuilt lazily

    def search(self, query: str, top_k: int = 10) -> List[tuple[str, float]]:
        """Return list of (doc_id, bm25_score) sorted descending."""
        if not self._corpus_tokens:
            return []
        if self._index is None:
            self._index = BM25Okapi(self._corpus_tokens)
        tokens = query.lower().split()
        scores = self._index.get_scores(tokens)
        ranked = sorted(
            zip(self._doc_ids, scores), key=lambda x: x[1], reverse=True
        )
        return ranked[:top_k]

    def remove(self, doc_id: str) -> None:
        if doc_id in self._doc_ids:
            idx = self._doc_ids.index(doc_id)
            del self._corpus_tokens[idx]
            del self._doc_ids[idx]
            del self._doc_texts[idx]
            self._index = None

    def clear(self) -> None:
        self._corpus_tokens.clear()
        self._doc_ids.clear()
        self._doc_texts.clear()
        self._index = None


# ------------------------------------------------------------------
# Vector store
# ------------------------------------------------------------------

class VectorStore:
    """Qdrant-backed vector store with optional BM25 hybrid search."""

    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
        qdrant_url: str = settings.qdrant_url,
        qdrant_api_key: Optional[str] = settings.qdrant_api_key,
    ) -> None:
        self.embeddings = embedding_service or EmbeddingService()
        self.client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        # Per-collection BM25 indexes (populated on add / load).
        self._bm25: Dict[str, BM25Index] = {}

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def create_collection(
        self,
        name: str,
        vector_size: int = settings.openai_embedding_dimensions,
    ) -> None:
        """Create a Qdrant collection if it does not exist."""
        existing = [c.name for c in self.client.get_collections().collections]
        if name not in existing:
            self.client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(
                    size=vector_size, distance=Distance.COSINE
                ),
            )

    def delete_collection(self, name: str) -> None:
        self.client.delete_collection(collection_name=name)
        self._bm25.pop(name, None)

    def list_collections(self) -> List[str]:
        return [c.name for c in self.client.get_collections().collections]

    # ------------------------------------------------------------------
    # Document operations
    # ------------------------------------------------------------------

    def add_documents(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        collection_name: str = settings.default_collection,
        ids: Optional[List[str]] = None,
    ) -> List[str]:
        """Embed and upsert documents into Qdrant + BM25 index.

        Returns the list of point IDs.
        """
        self.create_collection(collection_name)

        metadatas = metadatas or [{} for _ in texts]
        ids = ids or [str(uuid.uuid4()) for _ in texts]
        vectors = self.embeddings.embed_batch(texts)

        points = [
            PointStruct(
                id=doc_id,
                vector=vec,
                payload={"text": text, **meta},
            )
            for doc_id, vec, text, meta in zip(ids, vectors, texts, metadatas)
        ]
        self.client.upsert(collection_name=collection_name, points=points)

        # Update BM25 index.
        bm25 = self._bm25.setdefault(collection_name, BM25Index())
        for doc_id, text in zip(ids, texts):
            bm25.add(doc_id, text)

        return ids

    def delete_documents(
        self, ids: List[str], collection_name: str = settings.default_collection
    ) -> None:
        """Delete documents by ID from both Qdrant and BM25 index."""
        self.client.delete(
            collection_name=collection_name,
            points_selector=ids,
        )
        bm25 = self._bm25.get(collection_name)
        if bm25:
            for doc_id in ids:
                bm25.remove(doc_id)

    def update_document(
        self,
        doc_id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        collection_name: str = settings.default_collection,
    ) -> None:
        """Update a single document (re-embed and upsert)."""
        self.delete_documents([doc_id], collection_name)
        self.add_documents(
            [text],
            [metadata or {}],
            collection_name,
            ids=[doc_id],
        )

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def vector_search(
        self,
        query: str,
        collection_name: str = settings.default_collection,
        top_k: int = settings.top_k,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Pure dense-vector similarity search."""
        query_vector = self.embeddings.embed_text(query)
        qdrant_filter = self._build_filter(filter_metadata) if filter_metadata else None

        hits = self.client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            limit=top_k,
            query_filter=qdrant_filter,
        )
        return [
            SearchResult(
                id=str(h.id),
                text=h.payload.get("text", ""),
                score=h.score,
                metadata={k: v for k, v in h.payload.items() if k != "text"},
            )
            for h in hits
        ]

    def hybrid_search(
        self,
        query: str,
        collection_name: str = settings.default_collection,
        top_k: int = settings.top_k,
        bm25_weight: float = settings.bm25_weight,
        vector_weight: float = settings.vector_weight,
    ) -> List[SearchResult]:
        """Combine BM25 keyword search with dense vector search using
        Reciprocal Rank Fusion (RRF).

        RRF score for document *d*:
            score(d) = sum_over_rankers( 1 / (k + rank_i(d)) )
        where *k* is a constant (default 60).
        """
        vector_results = self.vector_search(query, collection_name, top_k=top_k * 2)

        bm25 = self._bm25.get(collection_name)
        bm25_ranked: List[tuple[str, float]] = []
        if bm25:
            bm25_ranked = bm25.search(query, top_k=top_k * 2)

        # Build lookup of id -> SearchResult from vector hits.
        result_map: Dict[str, SearchResult] = {r.id: r for r in vector_results}

        # RRF fusion
        rrf_k = 60
        rrf_scores: Dict[str, float] = {}

        for rank, res in enumerate(vector_results, start=1):
            rrf_scores[res.id] = rrf_scores.get(res.id, 0) + vector_weight / (rrf_k + rank)

        for rank, (doc_id, _bm25_score) in enumerate(bm25_ranked, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + bm25_weight / (rrf_k + rank)

        # Sort by fused score.
        sorted_ids = sorted(rrf_scores, key=rrf_scores.__getitem__, reverse=True)[:top_k]

        results: List[SearchResult] = []
        for doc_id in sorted_ids:
            if doc_id in result_map:
                res = result_map[doc_id]
                res.score = rrf_scores[doc_id]
                results.append(res)
        return results

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_filter(metadata: Dict[str, Any]) -> Filter:
        conditions = [
            FieldCondition(key=k, match=MatchValue(value=v))
            for k, v in metadata.items()
        ]
        return Filter(must=conditions)
