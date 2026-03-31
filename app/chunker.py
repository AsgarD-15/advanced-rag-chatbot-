"""Multiple chunking strategies for document splitting.

Provides three approaches with different trade-offs:

* **FixedSizeChunker** -- fast, deterministic, good baseline.
* **RecursiveChunker** -- splits on natural boundaries (paragraphs, sentences,
  words) before falling back to character-level splits.
* **SemanticChunker** -- groups consecutive sentences whose embeddings are
  similar, producing semantically coherent chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Protocol

import numpy as np


# ------------------------------------------------------------------
# Data model
# ------------------------------------------------------------------

@dataclass
class Chunk:
    """A single text chunk with provenance metadata."""

    text: str
    index: int
    metadata: dict = field(default_factory=dict)


# ------------------------------------------------------------------
# Strategy interface
# ------------------------------------------------------------------

class ChunkingStrategy(Protocol):
    """Protocol that every chunker must satisfy."""

    def chunk(self, text: str, metadata: Optional[dict] = None) -> List[Chunk]:
        ...


# ------------------------------------------------------------------
# 1. Fixed-size chunking with overlap
# ------------------------------------------------------------------

class FixedSizeChunker:
    """Split text into fixed-size windows with configurable overlap."""

    def __init__(self, chunk_size: int = 512, overlap: int = 64) -> None:
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str, metadata: Optional[dict] = None) -> List[Chunk]:
        metadata = metadata or {}
        chunks: List[Chunk] = []
        start = 0
        idx = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    Chunk(text=chunk_text, index=idx, metadata={**metadata})
                )
                idx += 1
            start += self.chunk_size - self.overlap
        return chunks


# ------------------------------------------------------------------
# 2. Recursive character text splitting
# ------------------------------------------------------------------

_DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


class RecursiveChunker:
    """Recursively split text using a hierarchy of separators.

    Tries to split on paragraph boundaries first, then sentences, then words,
    and finally falls back to character-level splitting -- keeping chunks
    under *chunk_size* characters whenever possible.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        overlap: int = 64,
        separators: Optional[List[str]] = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.separators = separators or _DEFAULT_SEPARATORS

    def chunk(self, text: str, metadata: Optional[dict] = None) -> List[Chunk]:
        metadata = metadata or {}
        raw_chunks = self._split(text, self.separators)
        # Merge small pieces back into chunks respecting chunk_size.
        merged = self._merge_chunks(raw_chunks)
        return [
            Chunk(text=t, index=i, metadata={**metadata})
            for i, t in enumerate(merged)
            if t.strip()
        ]

    # ---- internal helpers ----

    def _split(self, text: str, separators: List[str]) -> List[str]:
        if not separators:
            return [text]

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            # Character-level split -- cut at chunk_size.
            return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        parts = text.split(sep) if sep else [text]
        result: List[str] = []
        for part in parts:
            if len(part) <= self.chunk_size:
                result.append(part)
            else:
                result.extend(self._split(part, remaining_seps))
        return result

    def _merge_chunks(self, pieces: List[str]) -> List[str]:
        merged: List[str] = []
        current = ""
        for piece in pieces:
            candidate = f"{current} {piece}".strip() if current else piece
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    merged.append(current)
                current = piece
        if current:
            merged.append(current)

        # Apply overlap by prepending tail of previous chunk.
        if self.overlap > 0 and len(merged) > 1:
            overlapped: List[str] = [merged[0]]
            for i in range(1, len(merged)):
                prev_tail = merged[i - 1][-self.overlap :]
                overlapped.append(f"{prev_tail} {merged[i]}".strip())
            return overlapped
        return merged


# ------------------------------------------------------------------
# 3. Semantic chunking (sentence-similarity grouping)
# ------------------------------------------------------------------

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


class SemanticChunker:
    """Group consecutive sentences whose embeddings are similar.

    Uses a sliding window: when the cosine similarity between adjacent
    sentence embeddings drops below *threshold*, a new chunk boundary is
    created.  This produces chunks that are semantically coherent rather
    than arbitrarily sliced.

    Parameters
    ----------
    embedding_fn:
        Callable that takes a list of strings and returns a list of
        embedding vectors (list[float]).  Typically
        ``EmbeddingService().embed_batch``.
    threshold:
        Cosine-similarity threshold below which a split occurs.
    max_chunk_size:
        Hard upper limit on chunk length (characters).  Overlong groups
        are split with :class:`FixedSizeChunker` as a fallback.
    """

    def __init__(
        self,
        embedding_fn,
        threshold: float = 0.75,
        max_chunk_size: int = 1024,
    ) -> None:
        self.embedding_fn = embedding_fn
        self.threshold = threshold
        self.max_chunk_size = max_chunk_size
        self._fallback = FixedSizeChunker(chunk_size=max_chunk_size, overlap=64)

    def chunk(self, text: str, metadata: Optional[dict] = None) -> List[Chunk]:
        metadata = metadata or {}
        sentences = [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]

        if len(sentences) <= 1:
            return [Chunk(text=text.strip(), index=0, metadata={**metadata})]

        embeddings = self.embedding_fn(sentences)
        groups = self._group_by_similarity(sentences, embeddings)

        chunks: List[Chunk] = []
        idx = 0
        for group_text in groups:
            if len(group_text) > self.max_chunk_size:
                for sub in self._fallback.chunk(group_text, metadata):
                    sub.index = idx
                    chunks.append(sub)
                    idx += 1
            else:
                chunks.append(Chunk(text=group_text, index=idx, metadata={**metadata}))
                idx += 1
        return chunks

    # ---- internal helpers ----

    def _group_by_similarity(
        self, sentences: List[str], embeddings: List[List[float]]
    ) -> List[str]:
        groups: List[List[str]] = [[sentences[0]]]
        for i in range(1, len(sentences)):
            sim = self._cosine_similarity(embeddings[i - 1], embeddings[i])
            if sim >= self.threshold:
                groups[-1].append(sentences[i])
            else:
                groups.append([sentences[i]])
        return [" ".join(g) for g in groups]

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        a_arr = np.array(a, dtype=np.float32)
        b_arr = np.array(b, dtype=np.float32)
        dot = np.dot(a_arr, b_arr)
        norm = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
        if norm == 0:
            return 0.0
        return float(dot / norm)
