"""Typed configuration loader supporting environment variables and .env files."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional


def load_dotenv_file(path: Path) -> Dict[str, str]:
    """Parse a minimal KEY=VALUE .env file without external dependencies."""
    values: Dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


@dataclass(frozen=True)
class RAGConfig:
    """Unified settings for local and OpenAI-compatible RAG deployments."""

    embedding_provider: str = "hashed_tfidf"
    embedding_model: str = "BAAI/bge-m3"
    embedding_base_url: str = "http://127.0.0.1:8081/v1"
    embedding_api_key: str = "local-no-key"
    embedding_dim: int = 384

    llm_provider: str = "extractive"
    llm_model: str = "gemma-3-12b-it"
    llm_base_url: str = "http://127.0.0.1:8080/v1"
    llm_api_key: str = "local-no-key"
    llm_temperature: float = 0.2
    llm_max_tokens: int = 512

    retrieval_strategy: str = "hybrid_rerank"
    top_k: int = 5
    rrf_k: int = 60
    hybrid_alpha: float = 0.5
    chunk_size: int = 450
    chunk_overlap: int = 80
    index_dir: str = ".rag_index"
    request_timeout_s: float = 60.0

    @classmethod
    def from_env(cls, env_file: Optional[Path] = None) -> "RAGConfig":
        """Build configuration from environment variables with optional .env fallback."""
        file_vals = load_dotenv_file(env_file) if env_file else load_dotenv_file(Path(".env"))

        def get(key: str, default: str) -> str:
            return os.environ.get(key, file_vals.get(key, default))

        return cls(
            embedding_provider=get("RAG_EMBEDDING_PROVIDER", cls.embedding_provider),
            embedding_model=get("RAG_EMBEDDING_MODEL", cls.embedding_model),
            embedding_base_url=get("RAG_EMBEDDING_BASE_URL", cls.embedding_base_url),
            embedding_api_key=get("RAG_EMBEDDING_API_KEY", cls.embedding_api_key),
            embedding_dim=int(get("RAG_EMBEDDING_DIM", str(cls.embedding_dim))),
            llm_provider=get("RAG_LLM_PROVIDER", cls.llm_provider),
            llm_model=get("RAG_LLM_MODEL", cls.llm_model),
            llm_base_url=get("RAG_LLM_BASE_URL", cls.llm_base_url),
            llm_api_key=get("RAG_LLM_API_KEY", cls.llm_api_key),
            llm_temperature=float(get("RAG_LLM_TEMPERATURE", str(cls.llm_temperature))),
            llm_max_tokens=int(get("RAG_LLM_MAX_TOKENS", str(cls.llm_max_tokens))),
            retrieval_strategy=get("RAG_RETRIEVAL_STRATEGY", cls.retrieval_strategy),
            top_k=int(get("RAG_TOP_K", str(cls.top_k))),
            rrf_k=int(get("RAG_RRF_K", str(cls.rrf_k))),
            hybrid_alpha=float(get("RAG_HYBRID_ALPHA", str(cls.hybrid_alpha))),
            chunk_size=int(get("RAG_CHUNK_SIZE", str(cls.chunk_size))),
            chunk_overlap=int(get("RAG_CHUNK_OVERLAP", str(cls.chunk_overlap))),
            index_dir=get("RAG_INDEX_DIR", cls.index_dir),
            request_timeout_s=float(get("RAG_REQUEST_TIMEOUT_S", str(cls.request_timeout_s))),
        )
