"""Application configuration via environment variables.

Uses pydantic-settings to load and validate configuration from .env files
and environment variables with sensible defaults for local development.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the Advanced RAG Chatbot."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- OpenAI ---------------------------------------------------------
    openai_api_key: str = ""
    openai_model: str = "gpt-4o"
    openai_embedding_model: str = "text-embedding-3-small"
    openai_embedding_dimensions: int = 1536

    # --- Qdrant ---------------------------------------------------------
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    default_collection: str = "documents"

    # --- RAG defaults ---------------------------------------------------
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 10
    top_k_reranked: int = 5
    use_reranker: bool = True

    # --- Re-ranker ------------------------------------------------------
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- BM25 hybrid search ---------------------------------------------
    bm25_weight: float = 0.3
    vector_weight: float = 0.7

    # --- Embedding cache ------------------------------------------------
    embedding_cache_maxsize: int = 2048

    # --- API ------------------------------------------------------------
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "info"


settings = Settings()
