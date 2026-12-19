"""Unit tests for document ingestion and Persian chunkers."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from persian_rag.chunking import FixedSizeChunker, SentenceAwareChunker
from persian_rag.ingestion import Document, load_csv, load_jsonl


class IngestionAndChunkingTests(unittest.TestCase):
    def test_load_csv_normalizes_persian_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "news.csv"
            csv_path.write_text(
                "id,title,summary,category,link\n"
                "101,خبر هوش مصنوعي,توسعه مدل‌هاي محلي در سال ۱۴۰۴.,فناوری,https://example.com/101\n",
                encoding="utf-8",
            )
            docs = load_csv(csv_path)
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0].doc_id, "101")
            self.assertIn("مصنوعی", docs[0].title)
            self.assertIn("1404", docs[0].content)
            self.assertEqual(docs[0].metadata["link"], "https://example.com/101")

    def test_load_jsonl_preserves_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "docs.jsonl"
            p.write_text(
                '{"id": "d1", "title": "تست", "content": "متن نمونه", "category": "tech"}\n',
                encoding="utf-8",
            )
            docs = load_jsonl(p)
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0].metadata["category"], "tech")

    def test_fixed_size_chunker_overlap_and_coverage(self) -> None:
        doc = Document(doc_id="d1", title="عنوان", content="الف " * 120)
        chunks = FixedSizeChunker(chunk_size=100, overlap=20).chunk_document(doc)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(c.doc_id == "d1" for c in chunks))
        self.assertEqual(chunks[0].chunk_id, "d1#0")

    def test_sentence_aware_chunker_splits_persian_punctuation(self) -> None:
        text = (
            "مدل‌های زبانی محلی حریم خصوصی داده را حفظ می‌کنند. "
            "آیا استفاده از بازیابی ترکیبی دقت را افزایش می‌دهد؟ "
            "بله، ترکیب BM25 و جستجوی برداری عملکرد بهتری در فارسی دارد؛ "
            "به‌ویژه زمانی که نام‌های خاص یا اعداد در پرسش وجود دارند."
        )
        doc = Document(doc_id="d2", title="", content=text)
        chunks = SentenceAwareChunker(chunk_size=120, overlap_sentences=1).chunk_document(doc)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(all(c.text for c in chunks))


if __name__ == "__main__":
    unittest.main()
