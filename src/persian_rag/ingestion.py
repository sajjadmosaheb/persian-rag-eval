"""Document schema and multi-format loaders (JSONL, CSV, TXT/Markdown)."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .preprocessing import normalize_persian


@dataclass
class Document:
    """A normalized source document before chunking."""

    doc_id: str
    title: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        if self.title and self.title not in self.content[: len(self.title) + 12]:
            return f"{self.title}\n\n{self.content}".strip()
        return self.content.strip()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "content": self.content,
            "metadata": dict(self.metadata),
        }


@dataclass
class Chunk:
    """A retrievable passage linked back to its parent document."""

    chunk_id: str
    doc_id: str
    text: str
    title: str = ""
    chunk_index: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "text": self.text,
            "title": self.title,
            "chunk_index": self.chunk_index,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "Chunk":
        return cls(
            chunk_id=str(payload["chunk_id"]),
            doc_id=str(payload["doc_id"]),
            text=str(payload["text"]),
            title=str(payload.get("title", "")),
            chunk_index=int(payload.get("chunk_index", 0)),
            metadata=dict(payload.get("metadata", {})),
        )


def load_jsonl(path: Path, *, normalize: bool = True) -> List[Document]:
    """Load documents from a JSONL file (expects id/doc_id, title, content/summary)."""
    docs: List[Document] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            doc_id = str(item.get("doc_id") or item.get("id") or f"doc-{idx}")
            title = str(item.get("title") or "")
            content = str(item.get("content") or item.get("summary") or item.get("text") or "")
            if normalize:
                title = normalize_persian(title)
                content = normalize_persian(content, preserve_newlines=True)
            metadata = {
                k: v
                for k, v in item.items()
                if k not in {"doc_id", "id", "title", "content", "summary", "text"}
            }
            if content or title:
                docs.append(Document(doc_id=doc_id, title=title, content=content, metadata=metadata))
    return docs


def load_csv(
    path: Path,
    *,
    id_col: str = "id",
    title_col: str = "title",
    text_cols: Sequence[str] = ("summary", "content", "text"),
    limit: Optional[int] = None,
    normalize: bool = True,
) -> List[Document]:
    """Load tabular Persian corpora (e.g., news or knowledge-base CSV exports)."""
    docs: List[Document] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader, start=1):
            if limit is not None and len(docs) >= limit:
                break
            doc_id = str(row.get(id_col) or f"row-{idx}").strip()
            title = str(row.get(title_col) or "").strip()
            body_parts = [
                str(row[col]).strip()
                for col in text_cols
                if col in row and row[col] and str(row[col]).strip()
            ]
            content = "\n".join(body_parts)
            if normalize:
                title = normalize_persian(title)
                content = normalize_persian(content, preserve_newlines=True)
            if not (title or content):
                continue
            excluded = {id_col, title_col, *text_cols}
            metadata = {k: v for k, v in row.items() if k not in excluded and v is not None}
            docs.append(Document(doc_id=doc_id, title=title, content=content, metadata=metadata))
    return docs


def load_text_directory(path: Path, *, normalize: bool = True) -> List[Document]:
    """Load ``.txt`` and ``.md`` files recursively from a folder."""
    docs: List[Document] = []
    for file_path in sorted(path.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in {".txt", ".md"}:
            continue
        raw = file_path.read_text(encoding="utf-8")
        content = normalize_persian(raw, preserve_newlines=True) if normalize else raw.strip()
        if not content:
            continue
        rel = file_path.relative_to(path).as_posix()
        docs.append(
            Document(
                doc_id=file_path.stem,
                title=file_path.stem.replace("_", " ").replace("-", " "),
                content=content,
                metadata={"source": rel},
            )
        )
    return docs


def load_documents(path: Path, *, limit: Optional[int] = None) -> List[Document]:
    """Auto-detect input format (JSONL, CSV, or directory of TXT/MD files)."""
    if path.is_dir():
        docs = load_text_directory(path)
        return docs[:limit] if limit is not None else docs
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        docs = load_jsonl(path)
        return docs[:limit] if limit is not None else docs
    if suffix == ".csv":
        return load_csv(path, limit=limit)
    if suffix in {".txt", ".md"}:
        content = normalize_persian(path.read_text(encoding="utf-8"), preserve_newlines=True)
        return [Document(doc_id=path.stem, title=path.stem, content=content, metadata={"source": path.name})]
    raise ValueError(f"Unsupported corpus format: {path}")
