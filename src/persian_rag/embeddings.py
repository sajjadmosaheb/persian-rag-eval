"""Pluggable embedding providers for local and OpenAI-compatible API backends."""

from __future__ import annotations

import hashlib
import json
import math
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Sequence

from .config import RAGConfig
from .preprocessing import char_ngrams, tokenize_persian


class EmbeddingError(RuntimeError):
    """Raised when an embedding provider fails."""


class EmbeddingProvider(ABC):
    """Abstract interface for dense text embedding backends."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier for benchmarks and logs."""

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed a batch of documents into L2-normalized dense vectors."""

    def embed_query(self, query: str) -> List[float]:
        """Embed a single query string."""
        vectors = self.embed_texts([query])
        return vectors[0] if vectors else []


def _l2_normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    return [v / norm for v in vec]


class HashedSubwordEmbedding(EmbeddingProvider):
    """Deterministic zero-dependency subword + word hashed dense vector baseline.

    Combines Persian-normalized word unigrams (weight 1.5) and character 3-4 grams
    (weight 1.0) via signed feature hashing into an L2-normalized dense vector.
    Useful for GPU-free unit tests, CI, and offline baseline comparisons.
    """

    def __init__(self, dim: int = 384) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    @property
    def name(self) -> str:
        return f"hashed-subword-{self.dim}d"

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        bucket = val % self.dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        return bucket, sign

    def _embed_one(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        words = tokenize_persian(text, remove_stopwords=True, stem=True)
        for tok in words:
            b, s = self._hash_feature(f"w:{tok}")
            vec[b] += 1.5 * s
        for ng in char_ngrams(text, n_min=3, n_max=4):
            b, s = self._hash_feature(f"c:{ng}")
            vec[b] += 0.65 * s
        return _l2_normalize(vec)

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._embed_one(t) for t in texts]


class OpenAICompatibleEmbedding(EmbeddingProvider):
    """HTTP client for any OpenAI-compatible ``/v1/embeddings`` endpoint.

    Works with OpenAI API, local ``llama-server`` (llama.cpp), Ollama, vLLM,
    and OpenRouter simply by changing ``base_url``, ``model``, and ``api_key``.
    """

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str = "local-no-key",
        *,
        batch_size: int = 32,
        timeout_s: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.batch_size = max(1, batch_size)
        self.timeout_s = timeout_s

    @property
    def name(self) -> str:
        return f"openai-compat:{self.model}"

    def _post_batch(self, batch: Sequence[str]) -> List[List[float]]:
        url = f"{self.base_url}/embeddings"
        payload = json.dumps({"model": self.model, "input": list(batch)}).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            raise EmbeddingError(f"Embedding HTTP {exc.code} from {url}: {body}") from exc
        except Exception as exc:
            raise EmbeddingError(f"Embedding request to {url} failed: {exc}") from exc

        items = sorted(data.get("data", []), key=lambda item: item.get("index", 0))
        if len(items) != len(batch):
            raise EmbeddingError(
                f"Expected {len(batch)} embeddings from {url}, got {len(items)}"
            )
        return [_l2_normalize([float(x) for x in item["embedding"]]) for item in items]

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        vectors: List[List[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(self._post_batch(batch))
        return vectors


class SentenceTransformersEmbedding(EmbeddingProvider):
    """Local HuggingFace / SentenceTransformers provider (e.g., ``BAAI/bge-m3``).

    Lazy-imports ``sentence_transformers`` and ``torch`` so core workflows
    remain dependency-free when using API or lightweight baselines.
    """

    def __init__(self, model: str = "BAAI/bge-m3", device: Optional[str] = None) -> None:
        self.model_name = model
        self._device = device
        self._model = None

    @property
    def name(self) -> str:
        return f"local-st:{self.model_name}"

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "sentence-transformers is not installed. Install with: "
                "pip install 'persian-rag-eval[local]'"
            ) from exc
        device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = SentenceTransformer(self.model_name, device=device)
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        model = self._load()
        arr = model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)
        return [[float(x) for x in row] for row in arr.tolist()]


def build_embedding_provider(config: RAGConfig) -> EmbeddingProvider:
    """Factory that constructs the configured local or API embedding provider."""
    kind = config.embedding_provider.strip().lower()
    if kind in {"hashed_tfidf", "hashed", "local_light"}:
        return HashedSubwordEmbedding(dim=config.embedding_dim)
    if kind in {"openai", "openai_compatible", "api", "llamacpp", "ollama", "vllm"}:
        return OpenAICompatibleEmbedding(
            model=config.embedding_model,
            base_url=config.embedding_base_url,
            api_key=config.embedding_api_key,
            timeout_s=config.request_timeout_s,
        )
    if kind in {"sentence_transformers", "st", "local", "hf"}:
        return SentenceTransformersEmbedding(model=config.embedding_model)
    raise ValueError(f"Unknown embedding_provider: {config.embedding_provider!r}")
