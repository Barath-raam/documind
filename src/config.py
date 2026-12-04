"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


@dataclass
class AppConfig:
    """Centralized configuration for DocuMind AI."""

    llm_provider: str = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "").strip()

    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "sentence_transformers").strip().lower()
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip()

    max_file_size_mb: int = int(os.getenv("MAX_FILE_SIZE_MB", "50"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    top_k_chunks: int = int(os.getenv("TOP_K_CHUNKS", "6"))
    min_similarity_score: float = float(os.getenv("MIN_SIMILARITY_SCORE", "0.22"))
    data_dir: Path = Path(os.getenv("DATA_DIR", ".documind_data"))

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    def has_valid_llm_credentials(self) -> bool:
        if self.llm_provider == "gemini":
            return bool(self.gemini_api_key)
        if self.llm_provider in ("openai", "openai_compatible"):
            return bool(self.openai_api_key)
        return False


def get_config() -> AppConfig:
    """Return a fresh AppConfig instance reflecting current environment variables."""
    load_dotenv(override=False)
    return AppConfig()
