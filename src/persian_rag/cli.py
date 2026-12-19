"""Command-line interface for ingesting corpora, querying, chatting, and running IR benchmarks."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import List, Optional

from . import __version__
from .config import RAGConfig
from .evaluation import evaluate_strategies, format_markdown_table, load_eval_queries
from .ingestion import load_documents
from .pipeline import RAGPipeline


def _add_provider_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--env-file", type=Path, default=None, help="Optional .env file path")
    parser.add_argument(
        "--embedding-provider",
        default=None,
        help="Embedding provider: hashed_tfidf | openai_compatible | sentence_transformers",
    )
    parser.add_argument("--embedding-model", default=None, help="Embedding model name")
    parser.add_argument("--embedding-base-url", default=None, help="OpenAI-compatible embedding base URL")
    parser.add_argument(
        "--llm-provider",
        default=None,
        help="LLM provider: extractive | openai_compatible",
    )
    parser.add_argument("--llm-model", default=None, help="LLM model name")
    parser.add_argument("--llm-base-url", default=None, help="OpenAI-compatible LLM base URL")


def _resolve_config(args: argparse.Namespace) -> RAGConfig:
    cfg = RAGConfig.from_env(getattr(args, "env_file", None))
    updates = {}
    for field_name in (
        "embedding_provider",
        "embedding_model",
        "embedding_base_url",
        "llm_provider",
        "llm_model",
        "llm_base_url",
    ):
        val = getattr(args, field_name, None)
        if val is not None:
            updates[field_name] = val
    if getattr(args, "strategy", None):
        updates["retrieval_strategy"] = args.strategy
    if getattr(args, "top_k", None):
        updates["top_k"] = args.top_k
    if getattr(args, "chunk_size", None):
        updates["chunk_size"] = args.chunk_size
    return replace(cfg, **updates) if updates else cfg


def _cmd_ingest(args: argparse.Namespace) -> int:
    cfg = _resolve_config(args)
    docs = load_documents(args.input, limit=args.limit)
    pipe = RAGPipeline(cfg)
    n_chunks = pipe.index_documents(docs)
    index_dir = Path(args.index or cfg.index_dir)
    pipe.save_index(index_dir)
    print(
        f"Indexed {len(docs)} documents into {n_chunks} chunks "
        f"(embedder={pipe.embedder.name}) -> {index_dir}"
    )
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    cfg = _resolve_config(args)
    pipe = RAGPipeline(cfg)
    index_dir = Path(args.index or cfg.index_dir)
    if args.corpus:
        docs = load_documents(args.corpus, limit=args.limit)
        pipe.index_documents(docs)
    else:
        pipe.load_index(index_dir)

    result = pipe.ask(args.question, session_id=args.session_id, top_k=args.top_k)
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0

    print(f"\n[{result.strategy} | {result.model} | retrieval={result.retrieval_ms:.1f}ms | gen={result.generation_ms:.1f}ms]\n")
    print(result.answer)
    if result.citations:
        print("\nSources:")
        for c in result.citations:
            link_part = f" — {c.link}" if c.link else ""
            print(f"  [{c.index}] {c.title or c.doc_id} (doc={c.doc_id}, score={c.score:.4f}){link_part}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    cfg = _resolve_config(args)
    docs = load_documents(args.corpus, limit=args.limit)
    queries = load_eval_queries(args.queries)
    pipe = RAGPipeline(cfg)
    n_chunks = pipe.index_documents(docs)

    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    metrics = evaluate_strategies(pipe, queries, strategies=strategies, top_k=args.top_k or 5)
    table = format_markdown_table(metrics)

    print(
        f"Persian RAG Retrieval Benchmark "
        f"(docs={len(docs)}, chunks={n_chunks}, queries={len(queries)}, embedder={pipe.embedder.name})\n"
    )
    print(table)

    if args.output:
        payload = {
            "tool": "persian-rag-eval",
            "version": __version__,
            "corpus": str(args.corpus),
            "queries": str(args.queries),
            "num_documents": len(docs),
            "num_chunks": n_chunks,
            "num_queries": len(queries),
            "embedder": pipe.embedder.name,
            "chunk_size": cfg.chunk_size,
            "results": [m.to_dict() for m in metrics],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report -> {args.output}")
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    cfg = _resolve_config(args)
    pipe = RAGPipeline(cfg)
    if args.corpus:
        docs = load_documents(args.corpus)
        n_chunks = pipe.index_documents(docs)
        print(f"Loaded {len(docs)} documents ({n_chunks} chunks).")
    else:
        n_chunks = pipe.load_index(Path(args.index or cfg.index_dir))
        print(f"Loaded index ({n_chunks} chunks).")

    print(f"Interactive Persian RAG chat (strategy={cfg.retrieval_strategy}, llm={pipe.llm.name}). Type 'exit' to quit.\n")
    while True:
        try:
            q = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q or q.lower() in {"exit", "quit", "q"}:
            break
        res = pipe.ask(q, session_id=args.session_id)
        print(f"\nAssistant> {res.answer}")
        if res.citations:
            refs = ", ".join(f"[{c.index}] {c.title or c.doc_id}" for c in res.citations[:3])
            print(f"  Sources: {refs}")
        print()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="persian-rag",
        description="Modular Persian RAG pipeline and IR evaluation benchmark (local + API).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Load, normalize, chunk, embed, and persist a corpus")
    p_ingest.add_argument("--input", type=Path, required=True, help="JSONL, CSV, or directory of TXT/MD files")
    p_ingest.add_argument("--index", type=Path, default=None, help="Output index directory")
    p_ingest.add_argument("--chunk-size", type=int, default=None, help="Target chunk character size")
    p_ingest.add_argument("--limit", type=int, default=None, help="Optional max documents to ingest")
    _add_provider_args(p_ingest)
    p_ingest.set_defaults(func=_cmd_ingest)

    p_query = sub.add_parser("query", help="Ask a single question against an indexed corpus")
    p_query.add_argument("question", help="Persian or bilingual user question")
    p_query.add_argument("--index", type=Path, default=None, help="Persisted index directory")
    p_query.add_argument("--corpus", type=Path, default=None, help="Optional corpus file to index in-memory")
    p_query.add_argument("--limit", type=int, default=None, help="Optional max docs when using --corpus")
    p_query.add_argument("--strategy", default=None, help="bm25 | dense | hybrid | hybrid_rerank")
    p_query.add_argument("--top-k", type=int, default=None, help="Number of passages to retrieve")
    p_query.add_argument("--session-id", default="cli", help="Isolated session ID")
    p_query.add_argument("--json", action="store_true", help="Print structured JSON output")
    _add_provider_args(p_query)
    p_query.set_defaults(func=_cmd_query)

    p_eval = sub.add_parser("eval", help="Benchmark BM25, Dense, Hybrid, and Reranked retrieval")
    p_eval.add_argument("--corpus", type=Path, required=True, help="Corpus file (JSONL/CSV)")
    p_eval.add_argument("--queries", type=Path, required=True, help="Labeled evaluation queries JSONL")
    p_eval.add_argument("--strategies", default="bm25,dense,hybrid,hybrid_rerank", help="Comma-separated strategies")
    p_eval.add_argument("--top-k", type=int, default=5, help="Evaluation cutoff K")
    p_eval.add_argument("--chunk-size", type=int, default=None, help="Target chunk character size")
    p_eval.add_argument("--limit", type=int, default=None, help="Optional max documents")
    p_eval.add_argument("--output", type=Path, default=None, help="Optional JSON benchmark report path")
    _add_provider_args(p_eval)
    p_eval.set_defaults(func=_cmd_eval)

    p_chat = sub.add_parser("chat", help="Interactive multi-turn Persian RAG terminal chat")
    p_chat.add_argument("--index", type=Path, default=None, help="Persisted index directory")
    p_chat.add_argument("--corpus", type=Path, default=None, help="Optional corpus file to load in-memory")
    p_chat.add_argument("--strategy", default=None, help="bm25 | dense | hybrid | hybrid_rerank")
    p_chat.add_argument("--session-id", default="interactive", help="Isolated session ID")
    _add_provider_args(p_chat)
    p_chat.set_defaults(func=_cmd_chat)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
