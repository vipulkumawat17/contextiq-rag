"""All settings in one place, read from backend/.env.

Each field below matches a line in .env (same name, any case).
Later phases add more fields here (chunking, rerank, LLM, pricing).
"""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/.env, found from this file's location, so it works from any folder.
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_PATH, extra="ignore")

    # Qdrant (vector DB)
    qdrant_url: str = ":memory:"  # ":memory:" = a throwaway DB inside Python, handy offline
    qdrant_api_key: str | None = None
    qdrant_collection: str = "mini_rag"

    # Embeddings (Gemini)
    embedding_provider: str = "gemini"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    gemini_api_key: str | None = None


@lru_cache
def get_settings() -> Settings:
    """Read .env once and reuse the same Settings object everywhere."""
    return Settings()