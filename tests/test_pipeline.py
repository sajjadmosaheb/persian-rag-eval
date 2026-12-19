"""Unit tests for grounded RAG pipeline, citations, and per-session memory isolation."""

from __future__ import annotations

import unittest

from persian_rag.config import RAGConfig
from persian_rag.ingestion import Document
from persian_rag.pipeline import RAGPipeline


class PipelineTests(unittest.TestCase):
    def _build_pipeline(self) -> RAGPipeline:
        cfg = RAGConfig(
            embedding_provider="hashed_tfidf",
            llm_provider="extractive",
            retrieval_strategy="hybrid_rerank",
            top_k=3,
        )
        pipe = RAGPipeline(cfg)
        pipe.index_documents(
            [
                Document(
                    doc_id="d1",
                    title="پروتکل MCP برای دستیارهای سازمانی",
                    content="پروتکل MCP امکان اتصال امن مدل‌های زبانی به داشبوردها و سیستم تیکتینگ را به‌صورت فقط-خواندنی فراهم می‌کند.",
                    metadata={"link": "https://example.com/mcp"},
                ),
                Document(
                    doc_id="d2",
                    title="سیستم تریاژ هوشمند تیکت",
                    content="تریاژ هوشمند با تطبیق پیچیدگی تیکت و سطح تخصص کارشناس، زمان در جریان قرار گرفتن تیکت‌ها را تا 3 برابر سریع‌تر می‌کند.",
                    metadata={"link": "https://example.com/triage"},
                ),
            ]
        )
        return pipe

    def test_grounded_answer_includes_citations_and_links(self) -> None:
        pipe = self._build_pipeline()
        result = pipe.ask("پروتکل MCP چه کاربردی در داشبوردها دارد؟", session_id="user-a")
        self.assertFalse(result.abstained)
        self.assertTrue(result.citations)
        self.assertEqual(result.citations[0].doc_id, "d1")
        self.assertEqual(result.citations[0].link, "https://example.com/mcp")
        self.assertIn("[1]", result.answer)

    def test_sessions_are_strictly_isolated(self) -> None:
        pipe = self._build_pipeline()
        pipe.ask("پروتکل MCP چیست؟", session_id="alice")
        pipe.ask("تریاژ هوشمند چیست؟", session_id="bob")

        alice_hist = pipe.memory.get_history("alice")
        bob_hist = pipe.memory.get_history("bob")
        self.assertEqual(len(alice_hist), 1)
        self.assertEqual(len(bob_hist), 1)
        self.assertIn("MCP", alice_hist[0][0])
        self.assertNotIn("تریاژ", alice_hist[0][0])
        self.assertIn("تریاژ", bob_hist[0][0])

    def test_abstains_when_no_passages_pass_threshold(self) -> None:
        pipe = self._build_pipeline()
        result = pipe.ask("پرسش نامرتبط", min_score=999.0)
        self.assertTrue(result.abstained)
        self.assertEqual(result.citations, [])


if __name__ == "__main__":
    unittest.main()
