"""All settings in one place. Override any of them in a .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    docs_dir: Path = Path("docs")

    # Empty QDRANT_URL = embedded Qdrant stored in QDRANT_PATH (no Docker needed).
    qdrant_url: str = ""
    qdrant_path: Path = Path("data/qdrant")
    collection: str = "company_docs"

    # Retrieval models. Both run locally on CPU.
    embedding_model: str = "BAAI/bge-small-en-v1.5"  # MIT
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"  # Apache-2.0
    model_cache: Path = Path("data/models")

    # LLM, served by Ollama.
    ollama_url: str = "http://localhost:11434"
    llm_model: str = "qwen3:4b-instruct"  # Apache-2.0
    llm_think: bool | None = None  # set to false for "thinking" models like qwen3:8b
    llm_timeout_s: float = 300

    # Chunking, in words. 180 words stays well under the embedder's 512-token limit.
    chunk_words: int = 180
    overlap_words: int = 30

    # Retrieval funnel: candidates per search -> fused -> reranked -> sent to LLM.
    candidates: int = 30
    fused: int = 20
    top_k: int = 5

    max_upload_mb: int = 20


@lru_cache
def get_settings() -> Settings:
    return Settings()
