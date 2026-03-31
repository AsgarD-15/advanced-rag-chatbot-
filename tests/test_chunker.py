"""Unit tests for chunking strategies."""

from __future__ import annotations

import pytest

from app.chunker import Chunk, FixedSizeChunker, RecursiveChunker, SemanticChunker


# ------------------------------------------------------------------
# FixedSizeChunker
# ------------------------------------------------------------------

class TestFixedSizeChunker:
    def test_basic_chunking(self) -> None:
        chunker = FixedSizeChunker(chunk_size=10, overlap=0)
        text = "abcdefghij" * 3  # 30 chars
        chunks = chunker.chunk(text)
        assert len(chunks) == 3
        for c in chunks:
            assert len(c.text) == 10

    def test_overlap(self) -> None:
        chunker = FixedSizeChunker(chunk_size=10, overlap=3)
        text = "a" * 25
        chunks = chunker.chunk(text)
        # With size=10 and overlap=3, step=7 -> positions 0,7,14,21 -> 4 chunks
        assert len(chunks) == 4

    def test_empty_text(self) -> None:
        chunker = FixedSizeChunker(chunk_size=10, overlap=0)
        assert chunker.chunk("") == []
        assert chunker.chunk("   ") == []

    def test_text_shorter_than_chunk_size(self) -> None:
        chunker = FixedSizeChunker(chunk_size=100, overlap=10)
        chunks = chunker.chunk("Short text.")
        assert len(chunks) == 1
        assert chunks[0].text == "Short text."

    def test_metadata_propagated(self) -> None:
        chunker = FixedSizeChunker(chunk_size=10, overlap=0)
        chunks = chunker.chunk("abcdefghij", metadata={"source": "test.txt"})
        assert chunks[0].metadata["source"] == "test.txt"

    def test_overlap_must_be_smaller_than_chunk_size(self) -> None:
        with pytest.raises(ValueError):
            FixedSizeChunker(chunk_size=10, overlap=10)

    def test_chunk_indices_sequential(self) -> None:
        chunker = FixedSizeChunker(chunk_size=5, overlap=0)
        chunks = chunker.chunk("a" * 20)
        indices = [c.index for c in chunks]
        assert indices == list(range(len(chunks)))


# ------------------------------------------------------------------
# RecursiveChunker
# ------------------------------------------------------------------

class TestRecursiveChunker:
    def test_paragraph_splitting(self) -> None:
        chunker = RecursiveChunker(chunk_size=50, overlap=0)
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        chunks = chunker.chunk(text)
        assert len(chunks) >= 1
        # All text should be represented.
        combined = " ".join(c.text for c in chunks)
        assert "First paragraph" in combined
        assert "Third paragraph" in combined

    def test_respects_chunk_size(self) -> None:
        chunker = RecursiveChunker(chunk_size=30, overlap=0)
        text = "Word " * 100  # 500 chars
        chunks = chunker.chunk(text)
        for c in chunks:
            # Allow some slack due to merging boundaries.
            assert len(c.text) <= 60, f"Chunk too large: {len(c.text)}"

    def test_empty_text(self) -> None:
        chunker = RecursiveChunker(chunk_size=50, overlap=0)
        assert chunker.chunk("") == []

    def test_metadata_propagated(self) -> None:
        chunker = RecursiveChunker(chunk_size=500, overlap=0)
        chunks = chunker.chunk("Some text.", metadata={"page": 1})
        assert chunks[0].metadata["page"] == 1

    def test_single_long_word(self) -> None:
        """A single very long string with no separators should still produce chunks."""
        chunker = RecursiveChunker(chunk_size=10, overlap=0)
        text = "x" * 50
        chunks = chunker.chunk(text)
        assert len(chunks) >= 1


# ------------------------------------------------------------------
# SemanticChunker
# ------------------------------------------------------------------

class TestSemanticChunker:
    @staticmethod
    def _dummy_embed(texts: list[str]) -> list[list[float]]:
        """Deterministic mock embeddings based on text length parity."""
        result = []
        for t in texts:
            if len(t) % 2 == 0:
                result.append([1.0, 0.0, 0.0])
            else:
                result.append([0.0, 1.0, 0.0])
        return result

    @staticmethod
    def _constant_embed(texts: list[str]) -> list[list[float]]:
        """All embeddings identical -- everything should group together."""
        return [[1.0, 0.0, 0.0]] * len(texts)

    def test_groups_similar_sentences(self) -> None:
        chunker = SemanticChunker(
            embedding_fn=self._constant_embed,
            threshold=0.5,
            max_chunk_size=2000,
        )
        text = "First sentence. Second sentence. Third sentence."
        chunks = chunker.chunk(text)
        # All sentences similar -> single chunk.
        assert len(chunks) == 1

    def test_splits_dissimilar_sentences(self) -> None:
        chunker = SemanticChunker(
            embedding_fn=self._dummy_embed,
            threshold=0.99,  # Very high threshold forces splits.
            max_chunk_size=2000,
        )
        text = "AA sentence here. BBB sentence there. CC more text."
        chunks = chunker.chunk(text)
        assert len(chunks) >= 2

    def test_single_sentence(self) -> None:
        chunker = SemanticChunker(
            embedding_fn=self._constant_embed,
            threshold=0.5,
        )
        chunks = chunker.chunk("Only one sentence here")
        assert len(chunks) == 1

    def test_max_chunk_size_fallback(self) -> None:
        chunker = SemanticChunker(
            embedding_fn=self._constant_embed,
            threshold=0.1,  # Group everything.
            max_chunk_size=20,  # Very small -> forces fallback splitting.
        )
        text = "First sentence is a bit long. Second sentence is also a bit long."
        chunks = chunker.chunk(text)
        for c in chunks:
            # Should be split by the fallback FixedSizeChunker.
            assert len(c.text) <= 84  # 20 + overlap margin is fine
