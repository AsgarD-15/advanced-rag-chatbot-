"""Core RAG pipeline orchestrating retrieval, re-ranking, and generation.

Pipeline stages:
1. **Query transformation** -- generate multiple query variations via the LLM
   to improve recall (multi-query expansion).
2. **Hybrid retrieval** -- BM25 keyword + dense vector search with RRF fusion.
3. **Re-ranking** -- cross-encoder scores each (query, chunk) pair.
4. **Context compression** -- extract only the sentences relevant to the query.
5. **LLM generation** -- produce a cited answer from the compressed context.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from openai import OpenAI

from app.config import settings
from app.reranker import Reranker
from app.vector_store import SearchResult, VectorStore

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Data models
# ------------------------------------------------------------------

@dataclass
class Citation:
    """A source reference attached to the generated answer."""

    text: str
    source: str
    page: Optional[int] = None
    score: float = 0.0


@dataclass
class RAGResponse:
    """Full response from the RAG pipeline."""

    answer: str
    citations: List[Citation] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------
# Pipeline
# ------------------------------------------------------------------

class RAGPipeline:
    """End-to-end Retrieval-Augmented Generation pipeline."""

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        reranker: Optional[Reranker] = None,
        model: str = settings.openai_model,
    ) -> None:
        self.vector_store = vector_store or VectorStore()
        self.reranker = reranker or Reranker()
        self.model = model
        self.client = OpenAI(api_key=settings.openai_api_key)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def query(
        self,
        question: str,
        collection_name: str = settings.default_collection,
        top_k: int = settings.top_k,
        top_k_reranked: int = settings.top_k_reranked,
        use_reranker: bool = settings.use_reranker,
    ) -> RAGResponse:
        """Run the full RAG pipeline and return an answer with citations."""
        t0 = time.perf_counter()

        # 1. Multi-query expansion
        queries = self._expand_queries(question)

        # 2. Hybrid retrieval (deduplicated across expanded queries)
        all_results = self._retrieve(queries, collection_name, top_k)

        # 3. Re-ranking
        if use_reranker and self.reranker.is_available:
            reranked = self.reranker.rerank(
                question,
                [
                    {"text": r.text, "score": r.score, "metadata": r.metadata}
                    for r in all_results
                ],
                top_k=top_k_reranked,
            )
            context_chunks = [
                {"text": r.text, "score": r.rerank_score, "metadata": r.metadata}
                for r in reranked
            ]
        else:
            context_chunks = [
                {"text": r.text, "score": r.score, "metadata": r.metadata}
                for r in all_results[:top_k_reranked]
            ]

        # 4. Context compression
        compressed = self._compress_context(question, context_chunks)

        # 5. LLM generation with citations
        answer = self._generate(question, compressed)

        # Build citations
        citations = [
            Citation(
                text=chunk["text"][:200] + ("..." if len(chunk["text"]) > 200 else ""),
                source=chunk["metadata"].get("source", "unknown"),
                page=chunk["metadata"].get("page"),
                score=chunk["score"],
            )
            for chunk in compressed
        ]

        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        return RAGResponse(
            answer=answer,
            citations=citations,
            metadata={
                "num_chunks_retrieved": len(all_results),
                "num_chunks_after_rerank": len(context_chunks),
                "num_chunks_compressed": len(compressed),
                "model": self.model,
                "latency_ms": elapsed_ms,
                "queries_generated": queries,
            },
        )

    # ------------------------------------------------------------------
    # Stage 1: Multi-query expansion
    # ------------------------------------------------------------------

    def _expand_queries(self, question: str, n: int = 3) -> List[str]:
        """Generate *n* alternative phrasings of the question to improve recall."""
        prompt = (
            f"Generate {n} alternative search queries for the following question. "
            "Each query should approach the topic from a different angle to help "
            "retrieve relevant documents.  Return ONLY the queries, one per line.\n\n"
            f"Original question: {question}"
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=300,
            )
            raw = response.choices[0].message.content or ""
            queries = [
                line.strip().lstrip("0123456789.-) ")
                for line in raw.strip().splitlines()
                if line.strip()
            ]
            # Always include the original question.
            return [question] + queries[:n]
        except Exception as exc:
            logger.warning("Multi-query expansion failed: %s", exc)
            return [question]

    # ------------------------------------------------------------------
    # Stage 2: Hybrid retrieval
    # ------------------------------------------------------------------

    def _retrieve(
        self,
        queries: List[str],
        collection_name: str,
        top_k: int,
    ) -> List[SearchResult]:
        """Run hybrid search for each query and deduplicate."""
        seen_ids: set[str] = set()
        results: List[SearchResult] = []

        for q in queries:
            hits = self.vector_store.hybrid_search(
                query=q,
                collection_name=collection_name,
                top_k=top_k,
            )
            for hit in hits:
                if hit.id not in seen_ids:
                    seen_ids.add(hit.id)
                    results.append(hit)

        # Sort by score descending across all queries.
        results.sort(key=lambda r: r.score, reverse=True)
        return results

    # ------------------------------------------------------------------
    # Stage 4: Context compression
    # ------------------------------------------------------------------

    def _compress_context(
        self, question: str, chunks: List[dict]
    ) -> List[dict]:
        """Extract only sentences relevant to the question from each chunk.

        Uses a fast LLM call to identify the most pertinent sentences,
        reducing noise before final generation.
        """
        if not chunks:
            return []

        numbered = "\n\n".join(
            f"[Chunk {i+1}]:\n{c['text']}" for i, c in enumerate(chunks)
        )

        prompt = (
            "Given the question and the following text chunks, extract ONLY the "
            "sentences that are directly relevant to answering the question.  "
            "Preserve the chunk numbering.  If a chunk has no relevant content, "
            "omit it entirely.\n\n"
            f"Question: {question}\n\n{numbered}\n\n"
            "Return the relevant excerpts, preserving [Chunk N] labels."
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=2000,
            )
            compressed_text = response.choices[0].message.content or ""

            # Map compressed text back to chunk metadata.
            compressed_chunks: List[dict] = []
            for i, chunk in enumerate(chunks):
                label = f"[Chunk {i+1}]"
                if label in compressed_text:
                    # Find the text after the label until the next label or end.
                    pattern = re.escape(label) + r"[:\s]*(.*?)(?=\[Chunk \d+\]|$)"
                    match = re.search(pattern, compressed_text, re.DOTALL)
                    extracted = match.group(1).strip() if match else chunk["text"]
                    compressed_chunks.append(
                        {**chunk, "text": extracted or chunk["text"]}
                    )
            return compressed_chunks if compressed_chunks else chunks

        except Exception as exc:
            logger.warning("Context compression failed: %s", exc)
            return chunks

    # ------------------------------------------------------------------
    # Stage 5: LLM generation
    # ------------------------------------------------------------------

    def _generate(self, question: str, context_chunks: List[dict]) -> str:
        """Generate an answer grounded in the retrieved context."""
        if not context_chunks:
            return "I don't have enough context to answer this question."

        context = "\n\n".join(
            f"[Source {i+1}: {c['metadata'].get('source', 'unknown')}"
            f"{f', p.{c[\"metadata\"][\"page\"]}' if c['metadata'].get('page') else ''}]"
            f"\n{c['text']}"
            for i, c in enumerate(context_chunks)
        )

        system_prompt = (
            "You are a helpful assistant that answers questions based on the "
            "provided context.  Follow these rules:\n"
            "1. ONLY use information from the provided context.\n"
            "2. If the context does not contain the answer, say so clearly.\n"
            "3. Cite sources using [Source N] notation inline.\n"
            "4. Be concise but thorough."
        )

        user_prompt = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer (with inline citations):"
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=1500,
        )
        return response.choices[0].message.content or ""
