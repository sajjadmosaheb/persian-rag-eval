"""Unit tests for local and OpenAI-compatible embedding and LLM providers."""

from __future__ import annotations

import io
import json
import unittest
from unittest import mock

from persian_rag.config import RAGConfig
from persian_rag.embeddings import (
    HashedSubwordEmbedding,
    OpenAICompatibleEmbedding,
    build_embedding_provider,
)
from persian_rag.llm import (
    ExtractiveFallbackLLM,
    OpenAICompatibleLLM,
    build_llm_provider,
)


class FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class ProviderTests(unittest.TestCase):
    def test_hashed_subword_embedding_normalizes_and_aligns_persian_variants(self) -> None:
        emb = HashedSubwordEmbedding(dim=128)
        v1, v2, v3 = emb.embed_texts(
            [
                "سیستم بازیابی اطلاعات فارسی",
                "سيستم بازيابي اطلاعات فارسي",
                "مسابقات فوتبال لیگ قهرمانان اروپا",
            ]
        )
        self.assertEqual(len(v1), 128)
        sim_same = sum(a * b for a, b in zip(v1, v2))
        sim_diff = sum(a * b for a, b in zip(v1, v3))
        self.assertAlmostEqual(sim_same, 1.0, places=5)
        self.assertGreater(sim_same, sim_diff)

    def test_openai_compatible_embedding_calls_v1_embeddings(self) -> None:
        captured = {}

        def fake_urlopen(req, timeout=0):
            captured["url"] = req.full_url
            captured["auth"] = req.get_header("Authorization")
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return FakeHTTPResponse(
                {
                    "data": [
                        {"index": 1, "embedding": [0.0, 4.0]},
                        {"index": 0, "embedding": [3.0, 4.0]},
                    ]
                }
            )

        client = OpenAICompatibleEmbedding(
            model="text-embedding-3-small",
            base_url="https://api.example.com/v1/",
            api_key="sk-test",
        )
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            vecs = client.embed_texts(["متن اول", "متن دوم"])

        self.assertEqual(captured["url"], "https://api.example.com/v1/embeddings")
        self.assertEqual(captured["auth"], "Bearer sk-test")
        self.assertEqual(captured["body"]["model"], "text-embedding-3-small")
        self.assertAlmostEqual(vecs[0][0], 0.6, places=5)
        self.assertAlmostEqual(vecs[1][1], 1.0, places=5)

    def test_openai_compatible_llm_calls_chat_completions(self) -> None:
        def fake_urlopen(req, timeout=0):
            body = json.loads(req.data.decode("utf-8"))
            self.assertEqual(req.full_url, "http://127.0.0.1:8080/v1/chat/completions")
            self.assertEqual(body["model"], "gemma-3-12b-it")
            return FakeHTTPResponse(
                {
                    "model": "gemma-3-12b-it",
                    "choices": [{"message": {"content": "پاسخ مستند با منبع [1]"}}],
                    "usage": {"prompt_tokens": 42, "completion_tokens": 11},
                }
            )

        llm = OpenAICompatibleLLM(model="gemma-3-12b-it", base_url="http://127.0.0.1:8080/v1")
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            resp = llm.generate([{"role": "user", "content": "سلام"}])

        self.assertEqual(resp.text, "پاسخ مستند با منبع [1]")
        self.assertEqual(resp.prompt_tokens, 42)
        self.assertEqual(resp.completion_tokens, 11)

    def test_factories_support_local_and_api_modes(self) -> None:
        cfg_local = RAGConfig(embedding_provider="hashed_tfidf", llm_provider="extractive")
        self.assertIsInstance(build_embedding_provider(cfg_local), HashedSubwordEmbedding)
        self.assertIsInstance(build_llm_provider(cfg_local), ExtractiveFallbackLLM)

        cfg_api = RAGConfig(embedding_provider="openai_compatible", llm_provider="llamacpp")
        self.assertIsInstance(build_embedding_provider(cfg_api), OpenAICompatibleEmbedding)
        self.assertIsInstance(build_llm_provider(cfg_api), OpenAICompatibleLLM)


if __name__ == "__main__":
    unittest.main()
