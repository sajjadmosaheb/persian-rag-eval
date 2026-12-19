"""BM25, dense cosine vector store, ChromaDB adapter, and Hybrid RRF retrieval."""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .embeddings import EmbeddingProvider
from .ingestion import Chunk
from .preprocessing import tokenize_persian


@dataclass
class RetrievedChunk:
    """A single candidate chunk returned by a retriever or reranker."""

    chunk: Chunk
    score: float
    source: str


class BaseRetriever(ABC):
    """Abstract interface shared across lexical, dense, and hybrid retrievers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Identifier used in benchmark reports."""

    @abstractmethod
    def index(self, chunks: Sequence[Chunk]) -> None:
        """Build or replace the underlying search index."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        """Return up to ``top_k`` highest-scoring chunks for ``query``."""


class BM25Retriever(BaseRetriever):
    """Pure-Python Okapi BM25 retriever with Persian normalization and stemming."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: List[Chunk] = []
        self._doc_freqs: List[Counter[str]] = []
        self._doc_lens: List[int] = []
        self._avgdl: float = 0.0
        self._idf: Dict[str, float] = {}

    @property
    def name(self) -> str:
        return "bm25"

    def index(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        self._doc_freqs = []
        self._doc_lens = []
        df: Counter[str] = Counter()

        for chunk in self._chunks:
            # Give title tokens a modest 2x boost when present
            title_tokens = tokenize_persian(chunk.title) if chunk.title else []
            body_tokens = tokenize_persian(chunk.text)
            tokens = title_tokens + body_tokens
            tf = Counter(tokens)
            self._doc_freqs.append(tf)
            self._doc_lens.append(len(tokens))
            for term in tf:
                df[term] += 1

        n_docs = len(self._chunks)
        self._avgdl = (sum(self._doc_lens) / n_docs) if n_docs else 1.0
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        if not self._chunks:
            return []
        q_tokens = tokenize_persian(query)
        if not q_tokens:
            return []

        scored: List[RetrievedChunk] = []
        for idx, chunk in enumerate(self._chunks):
            tf = self._doc_freqs[idx]
            dl = self._doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if not freq:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scored.append(RetrievedChunk(chunk=chunk, score=score, source=self.name))

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


class DenseRetriever(BaseRetriever):
    """Portable L2-normalized cosine similarity retriever with JSON persistence."""

    def __init__(self, embedder: EmbeddingProvider) -> None:
        self.embedder = embedder
        self._chunks: List[Chunk] = []
        self._vectors: List[List[float]] = []

    @property
    def name(self) -> str:
        return f"dense({self.embedder.name})"

    def index(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        if not self._chunks:
            self._vectors = []
            return
        self._vectors = self.embedder.embed_texts([c.text for c in self._chunks])

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        if not self._chunks or not self._vectors:
            return []
        q_vec = self.embedder.embed_query(query)
        if not q_vec:
            return []

        scored: List[RetrievedChunk] = []
        for chunk, doc_vec in zip(self._chunks, self._vectors):
            dot = sum(a * b for a, b in zip(q_vec, doc_vec))
            scored.append(RetrievedChunk(chunk=chunk, score=dot, source="dense"))
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def save(self, directory: Path) -> None:
        """Persist chunks and vectors to a portable JSON index directory."""
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "embedder": self.embedder.name,
            "chunks": [c.to_dict() for c in self._chunks],
            "vectors": self._vectors,
        }
        (directory / "dense_index.json").write_text(
            json.dumps(payload, ensure_ascii=False),
            encoding="utf-8",
        )

    def load(self, directory: Path) -> List[Chunk]:
        """Restore chunks and vectors from disk."""
        data = json.loads((directory / "dense_index.json").read_text(encoding="utf-8"))
        self._chunks = [Chunk.from_dict(item) for item in data["chunks"]]
        self._vectors = data["vectors"]
        return list(self._chunks)


class ChromaVectorStore(BaseRetriever):
    """Optional persistent ChromaDB dense retriever (requires ``chromadb`` extra)."""

    def __init__(
        self,
        embedder: EmbeddingProvider,
        persist_dir: Path,
        collection_name: str = "persian_rag",
    ) -> None:
        self.embedder = embedder
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self._collection = None

    @property
    def name(self) -> str:
        return f"chroma({self.embedder.name})"

    def _get_collection(self):
        if self._collection is not None:
            return self._collection
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError(
                "chromadb is not installed. Install with: pip install 'persian-rag-eval[local]'"
            ) from exc
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        return self._collection

    def index(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            return
        collection = self._get_collection()
        vectors = self.embedder.embed_texts([c.text for c in chunks])
        batch_size = 100
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            batch_vecs = vectors[start : start + batch_size]
            collection.upsert(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                embeddings=batch_vecs,
                metadatas=[
                    {
                        "doc_id": c.doc_id,
                        "title": c.title,
                        "chunk_index": c.chunk_index,
                        **{k: str(v) for k, v in c.metadata.items()},
                    }
                    for c in batch
                ],
            )

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        collection = self._get_collection()
        q_vec = self.embedder.embed_query(query)
        res = collection.query(query_embeddings=[q_vec], n_results=top_k)
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        results: List[RetrievedChunk] = []
        for cid, text, meta, dist in zip(ids, docs, metas, dists):
            meta = dict(meta or {})
            doc_id = str(meta.pop("doc_id", cid))
            title = str(meta.pop("title", ""))
            chunk_idx = int(meta.pop("chunk_index", 0))
            chunk = Chunk(
                chunk_id=str(cid),
                doc_id=doc_id,
                text=str(text),
                title=title,
                chunk_index=chunk_idx,
                metadata=meta,
            )
            similarity = max(0.0, 1.0 - float(dist))
            results.append(RetrievedChunk(chunk=chunk, score=similarity, source="chroma"))
        return results


class HybridRRFRetriever(BaseRetriever):
    """Reciprocal Rank Fusion (RRF) combining lexical BM25 and dense vector search."""

    def __init__(
        self,
        lexical: BM25Retriever,
        dense: BaseRetriever,
        *,
        rrf_k: int = 60,
        alpha: float = 0.5,
        candidate_multiplier: int = 3,
    ) -> None:
        self.lexical = lexical
        self.dense = dense
        self.rrf_k = rrf_k
        self.alpha = max(0.0, min(1.0, alpha))
        self.candidate_multiplier = max(1, candidate_multiplier)

    @property
    def name(self) -> str:
        return "hybrid_rrf"

    def index(self, chunks: Sequence[Chunk]) -> None:
        self.lexical.index(chunks)
        self.dense.index(chunks)

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        pool_k = max(top_k * self.candidate_multiplier, 15)
        lex_hits = self.lexical.retrieve(query, top_k=pool_k)
        dense_hits = self.dense.retrieve(query, top_k=pool_k)

        fused: Dict[str, float] = {}
        chunk_map: Dict[str, Chunk] = {}

        for rank, item in enumerate(lex_hits, start=1):
            cid = item.chunk.chunk_id
            chunk_map[cid] = item.chunk
            fused[cid] = fused.get(cid, 0.0) + (1.0 - self.alpha) / (self.rrf_k + rank)

        for rank, item in enumerate(dense_hits, start=1):
            cid = item.chunk.chunk_id
            chunk_map[cid] = item.chunk
            fused[cid] = fused.get(cid, 0.0) + self.alpha / (self.rrf_k + rank)

        ranked = [
            RetrievedChunk(chunk=chunk_map[cid], score=score, source=self.name)
            for cid, score in fused.items()
        ]
        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:top_k]
