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

    # Chunking (measured in tokens, not characters)
    chunk_size_tokens: int = 1000
    chunk_overlap_tokens: int = 150

    # Reranker (Cohere)
    reranker_provider: str = "cohere"
    rerank_model: str = "rerank-v3.5"
    cohere_api_key: str | None = None

    # LLM (Gemini or Groq)
    llm_provider: str = "gemini"
    llm_model: str = "gemini-3.8-flash"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 700 # only used for Groq, Gemini ignores this
    groq_api_key: str | None = None

    # Query pipeline 
    retrieve_top_k: int = 12 #chunk from vector DB
    rerank_top_n: int = 4    #chunks kept after reranking, sent to LLM
    rerank_min_score: float = 0.15  #below this, a chunk as off-topic and dropped

    #Prices in USD , used for cost estimates in Phase 3
    llm_price_in_per_m: float = 0.0
    llm_price_out_per_m: float = 0.0
    embed_price_per_m: float = 0.0
    rerank_price_per_1k_searches: float = 0.0

    # API server (Phase 5)
    cors_origins: str = "http://localhost:8000,http://127.0.0.1:8000"  # comma-separated
    max_upload_mb: int = 5           # bigger uploads get "413 File too large"
    max_question_chars: int = 2000
    queries_per_minute: int = 8      # stay under Cohere's trial limit (10 rerank calls/min)

    #Deployment (Phase 6)
    # Empty = no password (fine on your own computer). Set it on the public
    # server: then every /api/... call except /api/health needs the header
    # "X-App-Password: <this value>". The web page asks for it once.
    app_password: str | None = None


@lru_cache
def get_settings() -> Settings:
    """Read .env once and reuse the same Settings object everywhere."""
    return Settings()