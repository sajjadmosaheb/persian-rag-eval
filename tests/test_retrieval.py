"""Unit tests for BM25, dense cosine, hybrid RRF, persistence, and reranking."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from persian_rag.embeddings import HashedSubwordEmbedding
from persian_rag.ingestion import Chunk
from persian_rag.reranker import LexicalCoverageReranker
from persian_rag.retrieval import BM25Retriever, DenseRetriever, HybridRRFRetriever


def sample_chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id="rag#0",
            doc_id="rag",
            title="معماری سیستم RAG سازمانی",
            text="سیستم بازیابی و تولید پاسخ با ترکیب BM25 و جستجوی برداری دقت بازیابی مستندات فارسی را افزایش می‌دهد.",
        ),
        Chunk(
            chunk_id="gpu#0",
            doc_id="gpu",
            title="بهینه‌سازی اجرای محلی llama.cpp",
            text="کوانتایزیشن GGUF و کش اکسپرت‌های MoE روی کارت گرافیک 16 گیگابایتی سرعت تولید توکن را تا 29 درصد افزایش می‌دهد.",
        ),
        Chunk(
            chunk_id="football#0",
            doc_id="football",
            title="مدل آماری پیش‌بینی فوتبال",
            text="مدل Dixon-Coles همراه با expected goals برای تخمین احتمال نتایج کم‌گل در مسابقات لیگ استفاده می‌شود.",
        ),
    ]


class RetrievalTests(unittest.TestCase):
    def test_bm25_handles_arabic_keyboard_variants(self) -> None:
        bm25 = BM25Retriever()
        bm25.index(sample_chunks())
        hits = bm25.retrieve("بهينه سازي سرعت توليد توكن روي كارت گرافيك ۱۶ گيگابايتي", top_k=2)
        self.assertTrue(hits)
        self.assertEqual(hits[0].chunk.doc_id, "gpu")

    def test_dense_retriever_save_and_load_round_trip(self) -> None:
        embedder = HashedSubwordEmbedding(dim=128)
        dense = DenseRetriever(embedder)
        dense.index(sample_chunks())

        with tempfile.TemporaryDirectory() as tmp:
            idx_dir = Path(tmp) / "idx"
            dense.save(idx_dir)

            restored = DenseRetriever(embedder)
            restored.load(idx_dir)
            hits = restored.retrieve("مدل آماری Dixon-Coles و پیش‌بینی فوتبال", top_k=2)
            self.assertEqual(hits[0].chunk.doc_id, "football")

    def test_hybrid_rrf_and_reranker_rank_relevant_chunk_first(self) -> None:
        chunks = sample_chunks()
        hybrid = HybridRRFRetriever(BM25Retriever(), DenseRetriever(HashedSubwordEmbedding(dim=128)))
        hybrid.index(chunks)

        candidates = hybrid.retrieve("ترکیب BM25 و جستجوی برداری برای RAG فارسی", top_k=3)
        reranked = LexicalCoverageReranker().rerank(
            "ترکیب BM25 و جستجوی برداری برای RAG فارسی",
            candidates,
            top_k=2,
        )
        self.assertEqual(reranked[0].chunk.doc_id, "rag")
        self.assertEqual(len(reranked), 2)


if __name__ == "__main__":
    unittest.main()
