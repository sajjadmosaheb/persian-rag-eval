"""Reproducible Information Retrieval evaluation harness for Persian RAG strategies."""

from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Set

from .pipeline import RAGPipeline


@dataclass(frozen=True)
class EvalQuery:
    """A single labeled evaluation query with ground-truth relevant document IDs."""

    query_id: str
    query: str
    relevant_doc_ids: Set[str]
    category: str = "general"


@dataclass
class StrategyMetrics:
    """Aggregated retrieval metrics for a single retrieval strategy."""

    strategy: str
    num_queries: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr_at_5: float
    ndcg_at_5: float
    latency_p50_ms: float
    latency_p95_ms: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "strategy": self.strategy,
            "num_queries": self.num_queries,
            "recall_at_1": round(self.recall_at_1, 4),
            "recall_at_3": round(self.recall_at_3, 4),
            "recall_at_5": round(self.recall_at_5, 4),
            "mrr_at_5": round(self.mrr_at_5, 4),
            "ndcg_at_5": round(self.ndcg_at_5, 4),
            "latency_p50_ms": round(self.latency_p50_ms, 3),
            "latency_p95_ms": round(self.latency_p95_ms, 3),
        }


def load_eval_queries(path: Path) -> List[EvalQuery]:
    """Load labeled Persian evaluation queries from JSONL."""
    queries: List[EvalQuery] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            rel = {str(doc_id) for doc_id in item.get("relevant_doc_ids", [])}
            queries.append(
                EvalQuery(
                    query_id=str(item.get("id") or f"q{idx}"),
                    query=str(item["query"]),
                    relevant_doc_ids=rel,
                    category=str(item.get("category", "general")),
                )
            )
    return queries


def _dedupe_doc_ids(doc_ids: Sequence[str]) -> List[str]:
    seen: Set[str] = set()
    ordered: List[str] = []
    for d in doc_ids:
        if d not in seen:
            seen.add(d)
            ordered.append(d)
    return ordered


def recall_at_k(retrieved_doc_ids: Sequence[str], relevant: Set[str], k: int) -> float:
    if not relevant:
        return 0.0
    top = set(_dedupe_doc_ids(retrieved_doc_ids)[:k])
    return len(top & relevant) / len(relevant)


def reciprocal_rank(retrieved_doc_ids: Sequence[str], relevant: Set[str], k: int = 5) -> float:
    for rank, doc_id in enumerate(_dedupe_doc_ids(retrieved_doc_ids)[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_doc_ids: Sequence[str], relevant: Set[str], k: int = 5) -> float:
    if not relevant:
        return 0.0
    deduped = _dedupe_doc_ids(retrieved_doc_ids)[:k]
    dcg = sum(
        (1.0 / math.log2(rank + 1))
        for rank, doc_id in enumerate(deduped, start=1)
        if doc_id in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return ordered[idx]


def evaluate_strategies(
    pipeline: RAGPipeline,
    queries: Sequence[EvalQuery],
    strategies: Sequence[str] = ("bm25", "dense", "hybrid", "hybrid_rerank"),
    *,
    top_k: int = 5,
) -> List[StrategyMetrics]:
    """Benchmark retrieval strategies on labeled queries and measure latency."""
    results: List[StrategyMetrics] = []
    for strat in strategies:
        r1s: List[float] = []
        r3s: List[float] = []
        r5s: List[float] = []
        mrrs: List[float] = []
        ndcgs: List[float] = []
        latencies: List[float] = []

        for q in queries:
            t0 = time.perf_counter()
            hits = pipeline.retrieve(q.query, strategy=strat, top_k=max(top_k, 5))
            latencies.append((time.perf_counter() - t0) * 1000.0)
            retrieved_ids = [h.chunk.doc_id for h in hits]
            r1s.append(recall_at_k(retrieved_ids, q.relevant_doc_ids, 1))
            r3s.append(recall_at_k(retrieved_ids, q.relevant_doc_ids, 3))
            r5s.append(recall_at_k(retrieved_ids, q.relevant_doc_ids, 5))
            mrrs.append(reciprocal_rank(retrieved_ids, q.relevant_doc_ids, 5))
            ndcgs.append(ndcg_at_k(retrieved_ids, q.relevant_doc_ids, 5))

        n = len(queries)
        results.append(
            StrategyMetrics(
                strategy=strat,
                num_queries=n,
                recall_at_1=statistics.mean(r1s) if r1s else 0.0,
                recall_at_3=statistics.mean(r3s) if r3s else 0.0,
                recall_at_5=statistics.mean(r5s) if r5s else 0.0,
                mrr_at_5=statistics.mean(mrrs) if mrrs else 0.0,
                ndcg_at_5=statistics.mean(ndcgs) if ndcgs else 0.0,
                latency_p50_ms=_percentile(latencies, 50.0),
                latency_p95_ms=_percentile(latencies, 95.0),
            )
        )
    return results


def format_markdown_table(metrics: Sequence[StrategyMetrics]) -> str:
    """Format strategy evaluation metrics as a GitHub-flavored Markdown table."""
    lines = [
        "| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | p50 (ms) | p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in metrics:
        lines.append(
            f"| `{m.strategy}` | {m.recall_at_1:.3f} | {m.recall_at_3:.3f} | "
            f"{m.recall_at_5:.3f} | {m.mrr_at_5:.3f} | {m.ndcg_at_5:.3f} | "
            f"{m.latency_p50_ms:.2f} | {m.latency_p95_ms:.2f} |"
        )
    return "\n".join(lines)
