"""Application configuration loaded from environment variables / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Central configuration for backend, ingestion, agents, and guardrails."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM Provider (Google Gemini)
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")

    # Orchestration & Guardrail Limits
    max_rounds: int = Field(default=2, ge=1, le=5, alias="MAX_ROUNDS")
    max_runs: int = Field(default=10, ge=3, le=30, alias="MAX_RUNS")
    max_writer_words: int = Field(default=80, ge=30, le=200, alias="MAX_WRITER_WORDS")
    min_writer_words: int = Field(default=8, ge=1, le=50, alias="MIN_WRITER_WORDS")
    search_top_k: int = Field(default=6, ge=1, le=20, alias="SEARCH_TOP_K")

    # Chunking parameters
    target_chunk_words: int = Field(default=200, ge=80, le=500)
    chunk_overlap_words: int = Field(default=30, ge=0, le=100)
    min_chunk_chars: int = Field(default=40, ge=10, le=200)

    # Storage paths
    data_dir: str = Field(default="data", alias="DATA_DIR")
    uploads_dir: str = Field(default="uploads", alias="UPLOADS_DIR")

    # API base URL (used by frontend)
    api_base_url: str = Field(default="http://127.0.0.1:8000", alias="API_BASE_URL")

    @property
    def data_path(self) -> Path:
        path = Path(self.data_dir)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def uploads_path(self) -> Path:
        path = Path(self.uploads_dir)
        return path if path.is_absolute() else PROJECT_ROOT / path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
