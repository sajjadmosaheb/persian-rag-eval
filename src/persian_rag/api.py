"""Optional FastAPI service exposing the Persian RAG pipeline over HTTP.

Install API extras with: ``pip install 'persian-rag-eval[api]'``
Run with: ``uvicorn persian_rag.api:create_app --factory --host 0.0.0.0 --port 8000``
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .config import RAGConfig
from .ingestion import load_documents
from .pipeline import RAGPipeline


def create_app(corpus_path: Optional[Path] = None, config: Optional[RAGConfig] = None):
    """Build a FastAPI application backed by ``RAGPipeline``."""
    try:
        from fastapi import FastAPI
        from pydantic import BaseModel, Field
    except ImportError as exc:
        raise RuntimeError(
            "FastAPI is not installed. Install with: pip install 'persian-rag-eval[api]'"
        ) from exc

    cfg = config or RAGConfig.from_env()
    pipeline = RAGPipeline(cfg)

    default_corpus = corpus_path or Path("data/sample_corpus.jsonl")
    index_dir = Path(cfg.index_dir)
    if (index_dir / "dense_index.json").is_file():
        pipeline.load_index(index_dir)
    elif default_corpus.is_file():
        pipeline.index_documents(load_documents(default_corpus))

    app = FastAPI(title="Persian RAG API", version="0.1.0")

    class QueryRequest(BaseModel):
        question: str = Field(..., min_length=2)
        session_id: str = Field(default="api-default")
        strategy: Optional[str] = Field(default=None)
        top_k: int = Field(default=5, ge=1, le=20)

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "embedder": pipeline.embedder.name,
            "llm": pipeline.llm.name,
            "strategy": cfg.retrieval_strategy,
        }

    @app.post("/query")
    def query(payload: QueryRequest):
        res = pipeline.ask(
            payload.question,
            session_id=payload.session_id,
            strategy=payload.strategy,
            top_k=payload.top_k,
        )
        return res.to_dict()

    return app
