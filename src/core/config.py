"""Validated runtime settings."""

from functools import lru_cache
import os
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)

    llm_mode: Literal["mock", "openai"] = "mock"
    dev_mode: bool = False
    openai_api_key: str = ""
    openai_base_url: str = ""
    llm_model: str = "gpt-4o-mini"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "datheon_documents"
    state_db_path: str = Field(
        default_factory=lambda: "/tmp/datheon_state.db" if os.getenv("VERCEL") else ":memory:"
    )
    ingest_root: Path = Path("data/sample_corpus")
    embedding_mode: Literal["mock", "sentence_transformer"] = "mock"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_mode: Literal["mock", "cross-encoder"] = "mock"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    min_rerank_score: float = Field(default=0.35, ge=0, le=1)
    jwt_secret: str = Field(
        default="dev-only-change-me-before-deploying-please",
        min_length=32,
        validation_alias=AliasChoices("JWT_SECRET_KEY", "JWT_SECRET"),
    )
    jwt_algorithm: Literal["HS256"] = "HS256"


@lru_cache
def get_settings() -> Settings:
    return Settings()
