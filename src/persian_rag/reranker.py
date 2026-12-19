"""Pluggable second-stage rerankers (lexical phrase/coverage & local cross-encoder)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

from .preprocessing import normalize_persian, tokenize_persian
from .retrieval import RetrievedChunk


class BaseReranker(ABC):
    """Abstract interface for second-stage passage reranking."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Identifier used in benchmark output."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int = 5,
    ) -> List[RetrievedChunk]:
        """Re-score and sort candidate passages for ``query``."""


class LexicalCoverageReranker(BaseReranker):
    """Fast zero-dependency reranker combining query coverage, bigrams, and title match.

    Complements dense/RRF retrieval by rewarding passages that cover all key query
    terms, match exact normalized Persian phrases/bigrams, and align with document
    titles.
    """

    def __init__(self, rrf_weight: float = 0.35) -> None:
        self.rrf_weight = rrf_weight

    @property
    def name(self) -> str:
        return "lexical-coverage-reranker"

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int = 5,
    ) -> List[RetrievedChunk]:
        if not candidates:
            return []

        q_norm = normalize_persian(query).lower()
        q_tokens = tokenize_persian(query)
        q_set = set(q_tokens)
        q_bigrams = {
            f"{q_tokens[i]} {q_tokens[i + 1]}" for i in range(len(q_tokens) - 1)
        }
        max_prior = max((c.score for c in candidates), default=1.0) or 1.0

        rescored: List[RetrievedChunk] = []
        for item in candidates:
            title_tokens = set(tokenize_persian(item.chunk.title)) if item.chunk.title else set()
            body_tokens = tokenize_persian(item.chunk.text)
            body_set = set(body_tokens)
            body_bigrams = {
                f"{body_tokens[i]} {body_tokens[i + 1]}"
                for i in range(len(body_tokens) - 1)
            }

            coverage = (len(q_set & (body_set | title_tokens)) / len(q_set)) if q_set else 0.0
            title_cov = (len(q_set & title_tokens) / len(q_set)) if q_set else 0.0
            bigram_cov = (len(q_bigrams & body_bigrams) / len(q_bigrams)) if q_bigrams else 0.0
            exact_phrase = 1.0 if (len(q_norm) >= 6 and q_norm in normalize_persian(item.chunk.text).lower()) else 0.0
            prior = item.score / max_prior

            final_score = (
                self.rrf_weight * prior
                + 0.35 * coverage
                + 0.15 * title_cov
                + 0.10 * bigram_cov
                + 0.05 * exact_phrase
            )
            rescored.append(
                RetrievedChunk(chunk=item.chunk, score=final_score, source="reranked")
            )

        rescored.sort(key=lambda r: r.score, reverse=True)
        return rescored[:top_k]


class CrossEncoderReranker(BaseReranker):
    """Optional HuggingFace Cross-Encoder reranker (e.g. ``BAAI/bge-reranker-v2-m3``)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self._device = device
        self._model = None

    @property
    def name(self) -> str:
        return f"cross-encoder:{self.model_name}"

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for CrossEncoderReranker. "
                "Install with: pip install 'persian-rag-eval[local]'"
            ) from exc
        self._model = CrossEncoder(self.model_name, device=self._device)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int = 5,
    ) -> List[RetrievedChunk]:
        if not candidates:
            return []
        model = self._load()
        pairs = [(query, c.chunk.text) for c in candidates]
        scores = model.predict(pairs)
        rescored = [
            RetrievedChunk(chunk=c.chunk, score=float(score), source=self.name)
            for c, score in zip(candidates, scores)
        ]
        rescored.sort(key=lambda r: r.score, reverse=True)
        return rescored[:top_k]
