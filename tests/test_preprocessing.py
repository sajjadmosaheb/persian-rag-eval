"""Unit tests for Persian normalization and tokenization."""

from __future__ import annotations

import unittest

from persian_rag.preprocessing import (
    char_ngrams,
    light_stem_persian,
    normalize_persian,
    tokenize_persian,
)


class PreprocessingTests(unittest.TestCase):
    def test_normalizes_arabic_letters_diacritics_and_digits(self) -> None:
        raw = "كِتاب‌هايِ هوش مصنوعي در سال ۱۴۰۴ و ١٤٠٤ با ۳۲۰۰۰ سند"
        norm = normalize_persian(raw)
        self.assertIn("کتاب‌های", norm)
        self.assertIn("مصنوعی", norm)
        self.assertIn("1404", norm)
        self.assertIn("32000", norm)
        self.assertNotIn("ك", norm)
        self.assertNotIn("ي", norm)

    def test_zwnj_and_plural_stemming_align_variants(self) -> None:
        t1 = tokenize_persian("مدل‌های زبانی محلی")
        t2 = tokenize_persian("مدلهای زبانی محلی")
        self.assertEqual(t1, t2)
        self.assertEqual(light_stem_persian("کتاب‌ها"), light_stem_persian("کتابها"))

    def test_stopwords_removed_and_numbers_kept(self) -> None:
        tokens = tokenize_persian("این یک تست برای نسخه 3 در پایتون است")
        self.assertIn("تست", tokens)
        self.assertIn("3", tokens)
        self.assertIn("پایتون", tokens)
        self.assertNotIn("این", tokens)
        self.assertNotIn("است", tokens)

    def test_char_ngrams_non_empty_for_persian_query(self) -> None:
        grams = char_ngrams("بازیابی ترکیبی فارسی")
        self.assertTrue(len(grams) > 5)


if __name__ == "__main__":
    unittest.main()
