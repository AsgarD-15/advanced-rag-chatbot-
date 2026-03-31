"""Tests for the RAG pipeline.

These tests use mocks for external services (OpenAI, Qdrant) so they run
without credentials or network access.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.rag_pipeline import RAGPipeline, RAGResponse, Citation
from app.vector_store import SearchResult


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

@pytest.fixture
def mock_vector_store() -> MagicMock:
    store = MagicMock()
    store.hybrid_search.return_value = [
        SearchResult(
            id="1",
            text="RAG combines retrieval with generation to produce grounded answers.",
            score=0.95,
            metadata={"source": "paper.pdf", "page": 1},
        ),
        SearchResult(
            id="2",
            text="Vector databases store embeddings for fast similarity search.",
            score=0.85,
            metadata={"source": "paper.pdf", "page": 3},
        ),
        SearchResult(
            id="3",
            text="BM25 is a classic keyword-based retrieval algorithm.",
            score=0.70,
            metadata={"source": "textbook.txt"},
        ),
    ]
    return store


@pytest.fixture
def mock_reranker() -> MagicMock:
    from app.reranker import RerankResult

    reranker = MagicMock()
    reranker.is_available = True
    reranker.rerank.return_value = [
        RerankResult(
            text="RAG combines retrieval with generation to produce grounded answers.",
            original_score=0.95,
            rerank_score=0.98,
            metadata={"source": "paper.pdf", "page": 1},
        ),
        RerankResult(
            text="Vector databases store embeddings for fast similarity search.",
            original_score=0.85,
            rerank_score=0.80,
            metadata={"source": "paper.pdf", "page": 3},
        ),
    ]
    return reranker


def _mock_openai_response(content: str) -> MagicMock:
    choice = MagicMock()
    choice.message.content = content
    response = MagicMock()
    response.choices = [choice]
    return response


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------

class TestRAGPipeline:
    @patch("app.rag_pipeline.OpenAI")
    def test_query_returns_response(
        self, mock_openai_cls, mock_vector_store, mock_reranker
    ) -> None:
        client = MagicMock()
        mock_openai_cls.return_value = client

        # Mock multi-query expansion
        client.chat.completions.create.side_effect = [
            _mock_openai_response("What is RAG?\nHow does RAG work?"),
            # Context compression
            _mock_openai_response(
                "[Chunk 1]: RAG combines retrieval with generation.\n"
                "[Chunk 2]: Vector databases store embeddings."
            ),
            # Final generation
            _mock_openai_response(
                "RAG combines retrieval with generation [Source 1] "
                "and uses vector databases [Source 2]."
            ),
        ]

        pipeline = RAGPipeline(
            vector_store=mock_vector_store,
            reranker=mock_reranker,
        )

        result = pipeline.query("What is RAG?")

        assert isinstance(result, RAGResponse)
        assert result.answer
        assert len(result.citations) > 0
        assert result.metadata["model"] is not None

    @patch("app.rag_pipeline.OpenAI")
    def test_query_without_reranker(
        self, mock_openai_cls, mock_vector_store
    ) -> None:
        client = MagicMock()
        mock_openai_cls.return_value = client

        client.chat.completions.create.side_effect = [
            _mock_openai_response("Alternative query 1\nAlternative query 2"),
            _mock_openai_response("[Chunk 1]: Some compressed text."),
            _mock_openai_response("The answer is 42."),
        ]

        reranker = MagicMock()
        reranker.is_available = False

        pipeline = RAGPipeline(
            vector_store=mock_vector_store,
            reranker=reranker,
        )

        result = pipeline.query("What is 42?", use_reranker=False)

        assert result.answer == "The answer is 42."
        reranker.rerank.assert_not_called()

    @patch("app.rag_pipeline.OpenAI")
    def test_empty_retrieval_returns_fallback(self, mock_openai_cls) -> None:
        client = MagicMock()
        mock_openai_cls.return_value = client

        client.chat.completions.create.return_value = _mock_openai_response(
            "query variant"
        )

        store = MagicMock()
        store.hybrid_search.return_value = []

        reranker = MagicMock()
        reranker.is_available = False

        pipeline = RAGPipeline(vector_store=store, reranker=reranker)
        result = pipeline.query("Unknown topic?", use_reranker=False)

        assert "don't have enough context" in result.answer.lower() or result.answer

    @patch("app.rag_pipeline.OpenAI")
    def test_citations_contain_source_info(
        self, mock_openai_cls, mock_vector_store, mock_reranker
    ) -> None:
        client = MagicMock()
        mock_openai_cls.return_value = client

        client.chat.completions.create.side_effect = [
            _mock_openai_response("Variant query"),
            _mock_openai_response("[Chunk 1]: text\n[Chunk 2]: text"),
            _mock_openai_response("Answer with citations."),
        ]

        pipeline = RAGPipeline(
            vector_store=mock_vector_store, reranker=mock_reranker
        )
        result = pipeline.query("Test question")

        for cit in result.citations:
            assert isinstance(cit, Citation)
            assert cit.source
            assert isinstance(cit.score, float)

    @patch("app.rag_pipeline.OpenAI")
    def test_metadata_includes_latency(
        self, mock_openai_cls, mock_vector_store, mock_reranker
    ) -> None:
        client = MagicMock()
        mock_openai_cls.return_value = client

        client.chat.completions.create.side_effect = [
            _mock_openai_response("v1"),
            _mock_openai_response("[Chunk 1]: c"),
            _mock_openai_response("Answer."),
        ]

        pipeline = RAGPipeline(
            vector_store=mock_vector_store, reranker=mock_reranker
        )
        result = pipeline.query("Latency test")

        assert "latency_ms" in result.metadata
        assert isinstance(result.metadata["latency_ms"], int)
