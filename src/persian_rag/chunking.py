"""Fixed-size and sentence-aware chunkers tailored for Persian prose."""

from __future__ import annotations

import re
from typing import Iterable, List

from .ingestion import Chunk, Document

# Split on Persian/Latin sentence terminators or blank lines
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?؟؛])\s+|\n{2,}")


class FixedSizeChunker:
    """Character-window chunker with configurable overlap."""

    def __init__(self, chunk_size: int = 450, overlap: int = 80) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_document(self, doc: Document) -> List[Chunk]:
        text = doc.full_text
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [
                Chunk(
                    chunk_id=f"{doc.doc_id}#0",
                    doc_id=doc.doc_id,
                    text=text,
                    title=doc.title,
                    chunk_index=0,
                    metadata=dict(doc.metadata),
                )
            ]

        chunks: List[Chunk] = []
        step = self.chunk_size - self.overlap
        idx = 0
        start = 0
        while start < len(text):
            end = min(len(text), start + self.chunk_size)
            window = text[start:end].strip()
            if window:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}#{idx}",
                        doc_id=doc.doc_id,
                        text=window,
                        title=doc.title,
                        chunk_index=idx,
                        metadata=dict(doc.metadata),
                    )
                )
                idx += 1
            if end >= len(text):
                break
            start += step
        return chunks

    def chunk_many(self, docs: Iterable[Document]) -> List[Chunk]:
        result: List[Chunk] = []
        for doc in docs:
            result.extend(self.chunk_document(doc))
        return result


class SentenceAwareChunker:
    """Groups Persian/English sentences into coherent passages up to ``chunk_size``."""

    def __init__(self, chunk_size: int = 450, overlap_sentences: int = 1) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap_sentences < 0:
            raise ValueError("overlap_sentences must be >= 0")
        self.chunk_size = chunk_size
        self.overlap_sentences = overlap_sentences

    def chunk_document(self, doc: Document) -> List[Chunk]:
        text = doc.full_text
        if not text:
            return []
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
        if not sentences:
            return []

        chunks: List[Chunk] = []
        current: List[str] = []
        current_len = 0
        idx = 0

        for sentence in sentences:
            add_len = len(sentence) + (1 if current else 0)
            if current and current_len + add_len > self.chunk_size:
                chunk_text = " ".join(current).strip()
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}#{idx}",
                        doc_id=doc.doc_id,
                        text=chunk_text,
                        title=doc.title,
                        chunk_index=idx,
                        metadata=dict(doc.metadata),
                    )
                )
                idx += 1
                if self.overlap_sentences > 0:
                    current = current[-self.overlap_sentences :]
                    current_len = sum(len(s) for s in current) + max(0, len(current) - 1)
                else:
                    current = []
                    current_len = 0

            # If a single sentence exceeds chunk_size, fall back to slicing it cleanly
            if not current and len(sentence) > self.chunk_size:
                fallback = FixedSizeChunker(chunk_size=self.chunk_size, overlap=min(80, self.chunk_size // 5))
                sub_doc = Document(doc_id=doc.doc_id, title="", content=sentence, metadata=doc.metadata)
                for sub in fallback.chunk_document(sub_doc):
                    chunks.append(
                        Chunk(
                            chunk_id=f"{doc.doc_id}#{idx}",
                            doc_id=doc.doc_id,
                            text=sub.text,
                            title=doc.title,
                            chunk_index=idx,
                            metadata=dict(doc.metadata),
                        )
                    )
                    idx += 1
                continue

            current.append(sentence)
            current_len += add_len

        if current:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{idx}",
                    doc_id=doc.doc_id,
                    text=" ".join(current).strip(),
                    title=doc.title,
                    chunk_index=idx,
                    metadata=dict(doc.metadata),
                )
            )
        return chunks

    def chunk_many(self, docs: Iterable[Document]) -> List[Chunk]:
        result: List[Chunk] = []
        for doc in docs:
            result.extend(self.chunk_document(doc))
        return result
