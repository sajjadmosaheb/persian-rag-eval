"""Unit tests for IR evaluation metrics and strategy benchmarking."""

from __future__ import annotations

import unittest

from persian_rag.evaluation import (
    EvalQuery,
    evaluate_strategies,
    format_markdown_table,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from persian_rag.ingestion import Document
from persian_rag.pipeline import RAGPipeline


class EvaluationMetricTests(unittest.TestCase):
    def test_metrics_deduplicate_repeated_doc_ids(self) -> None:
        # Two chunks from the same doc 'd1' should not inflate Recall or nDCG
        retrieved = ["d1", "d1", "d2", "d3"]
        relevant = {"d1", "d3"}
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 2), 0.5)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 3), 1.0)
        self.assertAlmostEqual(reciprocal_rank(retrieved, relevant, 5), 1.0)
        self.assertGreater(ndcg_at_k(retrieved, relevant, 5), 0.8)

    def test_reciprocal_rank_when_relevant_doc_is_second(self) -> None:
        self.assertAlmostEqual(reciprocal_rank(["d9", "d2", "d3"], {"d2"}, 5), 0.5)
        self.assertAlmostEqual(reciprocal_rank(["d9", "d8"], {"d2"}, 5), 0.0)

    def test_evaluate_strategies_returns_all_four_methods_and_markdown(self) -> None:
        pipe = RAGPipeline()
        pipe.index_documents(
            [
                Document("a", "کوانتایزیشن GGUF", "کاهش مصرف حافظه VRAM با کوانتایزیشن 4 بیتی GGUF در llama.cpp."),
                Document("b", "جستجوی ترکیبی BM25", "ترکیب BM25 با جستجوی برداری دقت بازیابی فارسی را بالا می‌برد."),
            ]
        )
        queries = [
            EvalQuery("q1", "کاهش حافظه VRAM با GGUF", {"a"}),
            EvalQuery("q2", "ترکیب BM25 و جستجوی برداری فارسی", {"b"}),
        ]
        metrics = evaluate_strategies(pipe, queries)
        self.assertEqual(len(metrics), 4)
        self.assertTrue(all(m.recall_at_5 == 1.0 for m in metrics))
        table = format_markdown_table(metrics)
        self.assertIn("`hybrid_rerank`", table)


if __name__ == "__main__":
    unittest.main()
