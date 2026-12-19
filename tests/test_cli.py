"""CLI integration tests for ingest, query, and eval commands."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from persian_rag.cli import main


class CLITests(unittest.TestCase):
    def test_ingest_query_and_eval_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus.jsonl"
            queries = root / "queries.jsonl"
            idx_dir = root / "index"
            report_path = root / "report.json"

            corpus.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "id": "doc1",
                                "title": "بهینه‌سازی llama.cpp",
                                "content": "ابزار llamacpp-autotune تنظیمات کش اکسپرت MoE را برای کاهش مصرف VRAM و افزایش سرعت تولید توکن می‌سنجد.",
                                "link": "https://example.com/1",
                            },
                            ensure_ascii=False,
                        ),
                        json.dumps(
                            {
                                "id": "doc2",
                                "title": "ارزیابی RAG فارسی",
                                "content": "برای ارزیابی سیستم‌های بازیابی فارسی از معیارهای Recall@5، MRR و nDCG استفاده می‌شود.",
                                "link": "https://example.com/2",
                            },
                            ensure_ascii=False,
                        ),
                    ]
                ),
                encoding="utf-8",
            )
            queries.write_text(
                json.dumps(
                    {
                        "id": "q1",
                        "query": "معیارهای ارزیابی بازیابی فارسی چیست؟",
                        "relevant_doc_ids": ["doc2"],
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_ingest = main(["ingest", "--input", str(corpus), "--index", str(idx_dir)])
            self.assertEqual(rc_ingest, 0)
            self.assertTrue((idx_dir / "dense_index.json").is_file())

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_query = main(
                    ["query", "معیارهای ارزیابی RAG فارسی کدام‌اند؟", "--index", str(idx_dir), "--json"]
                )
            self.assertEqual(rc_query, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["citations"][0]["doc_id"], "doc2")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_eval = main(
                    [
                        "eval",
                        "--corpus",
                        str(corpus),
                        "--queries",
                        str(queries),
                        "--output",
                        str(report_path),
                    ]
                )
            self.assertEqual(rc_eval, 0)
            saved = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["num_queries"], 1)
            self.assertEqual(len(saved["results"]), 4)


if __name__ == "__main__":
    unittest.main()
