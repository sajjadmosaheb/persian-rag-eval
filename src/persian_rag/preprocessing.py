"""Persian text normalization, tokenization, and morphological feature helpers."""

from __future__ import annotations

import re
from typing import List, Set

# Character translation table: Arabic variants & digits -> standard Persian/ASCII
_CHAR_MAP = str.maketrans(
    {
        "\u064a": "\u06cc",  # Arabic Yeh -> Persian Yeh (ی)
        "\u0649": "\u06cc",  # Alef Maksura -> Persian Yeh (ی)
        "\u0643": "\u06a9",  # Arabic Kaf -> Persian Kaf (ک)
        "\u0629": "\u0647",  # Teh Marbuta -> Heh (ه)
        "\u06c0": "\u0647",  # Heh with Yeh above -> Heh (ه)
        "\u0623": "\u0627",  # Alef with Hamza above -> Alef (ا)
        "\u0625": "\u0627",  # Alef with Hamza below -> Alef (ا)
        "\u0671": "\u0627",  # Alef Wasla -> Alef (ا)
        "\u0624": "\u0648",  # Waw with Hamza -> Waw (و)
        "\u0640": "",        # Tatweel / Kashida
        "\u200f": "",        # Right-to-left mark
        "\u200e": "",        # Left-to-right mark
        "\ufeff": "",        # BOM
        # Persian digits -> ASCII
        "۰": "0",
        "۱": "1",
        "۲": "2",
        "۳": "3",
        "۴": "4",
        "۵": "5",
        "۶": "6",
        "۷": "7",
        "۸": "8",
        "۹": "9",
        # Arabic-Indic digits -> ASCII
        "٠": "0",
        "١": "1",
        "٢": "2",
        "٣": "3",
        "٤": "4",
        "٥": "5",
        "٦": "6",
        "٧": "7",
        "٨": "8",
        "٩": "9",
    }
)

_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670\u06d6-\u06ed]")
_MULTI_ZWNJ_RE = re.compile(r"\u200c+")
_SPACE_ZWNJ_RE = re.compile(r"\s*\u200c\s*")
_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_TOKEN_RE = re.compile(r"[\u0600-\u06ff\u200ca-zA-Z0-9]+")

# Common Persian prefixes/suffixes attached with or without ZWNJ
_PLURAL_SUFFIX_RE = re.compile(r"\u200c?(?:های|هایی|ها|تر|ترین)$")
_PREFIX_RE = re.compile(r"^(?:نمی|می)\u200c")

PERSIAN_STOPWORDS: Set[str] = {
    "و",
    "در",
    "به",
    "از",
    "که",
    "این",
    "را",
    "با",
    "است",
    "برای",
    "آن",
    "یک",
    "شود",
    "شده",
    "خود",
    "ها",
    "های",
    "می",
    "تا",
    "بر",
    "هم",
    "نیز",
    "اما",
    "یا",
    "بود",
    "دارد",
    "کرد",
    "های",
    "هایش",
    "هایم",
    "هایتان",
    "ای",
    "شد",
    "اگر",
    "چه",
    "چرا",
    "چگونه",
    "کدام",
    "آیا",
    "های",
    "اند",
    "هستند",
    "باشد",
    "می‌شود",
    "میشود",
    "می‌کند",
    "میکند",
    "اینکه",
    "توسط",
    "روی",
    "بین",
    "همه",
    "هر",
    "پس",
    "های",
    "the",
    "is",
    "are",
    "in",
    "of",
    "to",
    "and",
    "for",
    "on",
    "with",
    "a",
    "an",
}


def normalize_persian(text: str, *, preserve_newlines: bool = False) -> str:
    """Normalize Persian/Arabic Unicode variants, digits, diacritics, and ZWNJ."""
    if not text:
        return ""
    cleaned = text.translate(_CHAR_MAP)
    cleaned = _DIACRITICS_RE.sub("", cleaned)
    cleaned = _MULTI_ZWNJ_RE.sub("\u200c", cleaned)
    # Remove ZWNJ adjacent to whitespace (often produced by copy-paste/OCR)
    cleaned = re.sub(r"\s+\u200c|\u200c+\s+", " ", cleaned)
    if preserve_newlines:
        cleaned = _WHITESPACE_RE.sub(" ", cleaned)
        cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
        cleaned = "\n".join(line.strip() for line in cleaned.splitlines())
    else:
        cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def light_stem_persian(token: str) -> str:
    """Apply conservative Persian morphological normalization for lexical search.

    Handles ZWNJ differences (e.g. ``کتاب‌ها`` / ``کتابها`` -> ``کتاب``,
    ``می‌شود`` -> ``شود``) without aggressive over-stemming.
    """
    t = token.lower().strip("\u200c")
    if len(t) <= 3:
        return t.replace("\u200c", "")
    t = _PREFIX_RE.sub("", t)
    if len(t) > 4:
        t = _PLURAL_SUFFIX_RE.sub("", t)
    return t.replace("\u200c", "")


def tokenize_persian(
    text: str,
    *,
    remove_stopwords: bool = True,
    stem: bool = True,
) -> List[str]:
    """Tokenize normalized Persian/English mixed text for BM25 and lexical scoring."""
    normalized = normalize_persian(text)
    tokens: List[str] = []
    for raw in _TOKEN_RE.findall(normalized):
        tok = raw.lower().strip("\u200c")
        if not tok:
            continue
        if remove_stopwords and (tok in PERSIAN_STOPWORDS or tok.replace("\u200c", "") in PERSIAN_STOPWORDS):
            continue
        if stem:
            tok = light_stem_persian(tok)
        else:
            tok = tok.replace("\u200c", "")
        if len(tok) < 2 and not tok.isdigit():
            continue
        if remove_stopwords and tok in PERSIAN_STOPWORDS:
            continue
        tokens.append(tok)
    return tokens


def char_ngrams(text: str, n_min: int = 3, n_max: int = 4) -> List[str]:
    """Extract character n-grams from normalized tokens for morphological resilience."""
    tokens = tokenize_persian(text, remove_stopwords=True, stem=True)
    grams: List[str] = []
    for tok in tokens:
        padded = f"<{tok}>"
        length = len(padded)
        for n in range(n_min, n_max + 1):
            if length < n:
                continue
            for idx in range(length - n + 1):
                grams.append(padded[idx : idx + n])
    return grams
