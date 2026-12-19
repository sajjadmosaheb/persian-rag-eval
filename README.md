# persian-rag-eval

[![CI](https://github.com/sajjadmosaheb/persian-rag-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/sajjadmosaheb/persian-rag-eval/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**A modular Persian Retrieval-Augmented Generation (RAG) pipeline and reproducible IR evaluation benchmark supporting both 100% local inference and OpenAI-compatible APIs for embeddings and LLMs.**

---

## Why This Exists

Building reliable Persian RAG systems in production exposes failure modes that English tutorials rarely cover:

- **Unicode & morphological drift:** Arabic vs. Persian characters (`ي`/`ی`, `ك`/`ک`), inconsistent Zero-Width Non-Joiner (`ZWNJ` / نیم‌فاصله) in words like `کتاب‌ها` vs. `کتابها`, Arabic/Persian numerals (`۱۴۰۴` vs. `1404`), and colloquial vs. formal phrasing degrade naive search.
- **Provider lock-in:** Enterprise deployments frequently prototype on cloud APIs (OpenAI / OpenRouter) and later migrate to air-gapped on-premise servers (`llama.cpp`, `vLLM`, `Ollama`, `BAAI/bge-m3`). Both embedding and generation backends should swap via configuration without rewriting pipeline logic.
- **Unmeasured retrieval quality:** Evaluating end-to-end RAG starts with measuring retrieval (`Recall@K`, `MRR`, `nDCG`, and latency) across lexical, dense, hybrid, and reranked strategies on a labeled benchmark.
- **Safety & concurrency:** Real support chatbots need prompt-injection data isolation, explicit abstention when context is missing, inline citations, and thread-safe per-session conversation memory.

---

## Architecture

```text
  Documents (CSV / JSONL / TXT / MD)
                 │
                 ▼
    ┌─────────────────────────┐
    │ Persian Normalizer      │  ي/ك → ی/ک · digits · diacritics · ZWNJ
    └────────────┬────────────┘
                 ▼
    ┌─────────────────────────┐
    │ Sentence-Aware Chunker  │  Persian punctuation (؟ ؛ .) + overlap
    └────────────┬────────────┘
                 ├──────────────────────────────┐
                 ▼                              ▼
    ┌─────────────────────────┐    ┌─────────────────────────────┐
    │ BM25 Retriever          │    │ Dense Vector Store          │
    │ (Persian-stemmed Okapi) │    │ JSON Index / ChromaDB       │
    └────────────┬────────────┘    │ (Local ST / llama.cpp / API)│
                 │                 └──────────────┬──────────────┘
                 └───────────────┬────────────────┘
                                 ▼
                  ┌─────────────────────────────┐
                  │ Hybrid Reciprocal Rank      │
                  │ Fusion (RRF) + Reranker     │
                  └──────────────┬──────────────┘
                                 ▼
                  ┌─────────────────────────────┐
                  │ Grounded Persian Generator  │  Citations [1],[2] · Abstention
                  │ (llama.cpp / vLLM / OpenAI) │  Prompt-Injection Defense
                  └─────────────────────────────┘
```

---

## Dual-Mode Providers (Local + Cloud API)

Both the **Embedding Provider** and the **LLM Provider** are independently configurable via CLI flags or `.env` (see [`.env.example`](.env.example)):

| Component | Local Mode (Air-Gapped / GPU / CPU) | Cloud / OpenAI-Compatible API Mode |
| --- | --- | --- |
| **Embeddings** | `sentence_transformers` (`BAAI/bge-m3`, `multilingual-e5`), `openai_compatible` pointing to local `llama-server` / `Ollama`, or zero-dep `hashed_tfidf` baseline | `openai_compatible` (`https://api.openai.com/v1` with `text-embedding-3-small`, OpenRouter, etc.) |
| **LLM** | `openai_compatible` pointing to local `llama-server` (e.g., tuned with [`llamacpp-autotune`](https://github.com/sajjadmosaheb/llamacpp-autotune)), `vLLM`, or `Ollama`; plus offline `extractive` fallback | `openai_compatible` (`https://api.openai.com/v1`, Gemini OpenAI-compat, OpenRouter, etc.) |
| **Vector Store** | Built-in portable JSON index (zero native deps) or optional persistent `ChromaDB` | — |

---

## Quick Start

The core package, CLI, tests, and baseline benchmark require **zero third-party dependencies** (Python 3.10+ standard library only):

```bash
git clone https://github.com/sajjadmosaheb/persian-rag-eval.git
cd persian-rag-eval
```

### 1. Run the Reproducible Persian Retrieval Benchmark

```bash
PYTHONPATH=src python3 -m persian_rag eval \
  --corpus data/sample_corpus.jsonl \
  --queries data/eval_queries.jsonl \
  --output benchmarks/results.json
```

### 2. Ingest a Corpus (JSONL, CSV, or TXT/MD Folder) and Query

```bash
# Index the included Persian corpus (or any Persian CSV with id/title/summary columns)
PYTHONPATH=src python3 -m persian_rag ingest \
  --input data/sample_corpus.jsonl \
  --index .rag_index

# Ask a question offline (extractive grounded mode)
PYTHONPATH=src python3 -m persian_rag query \
  "چطور از نشت تاریخچه گفتگو بین کاربران همزمان جلوگیری می‌شود؟" \
  --index .rag_index
```

### 3. Connect to Local `llama.cpp` / `Ollama` or OpenAI API

**100% Local (`llama-server` + local `BAAI/bge-m3`):**
```bash
pip install -e ".[local]"
PYTHONPATH=src python3 -m persian_rag query "نقش پارامتر moe-cache-mib چیست؟" \
  --corpus data/sample_corpus.jsonl \
  --embedding-provider sentence_transformers \
  --embedding-model BAAI/bge-m3 \
  --llm-provider openai_compatible \
  --llm-base-url http://127.0.0.1:8080/v1 \
  --llm-model gemma-3-12b-it
```

**Cloud API (OpenAI Embeddings + OpenAI LLM):**
```bash
export RAG_EMBEDDING_API_KEY="sk-..."
export RAG_LLM_API_KEY="sk-..."
PYTHONPATH=src python3 -m persian_rag query "تفاوت ChromaDB و Qdrant چیست؟" \
  --corpus data/sample_corpus.jsonl \
  --embedding-provider openai_compatible \
  --embedding-base-url https://api.openai.com/v1 \
  --embedding-model text-embedding-3-small \
  --llm-provider openai_compatible \
  --llm-base-url https://api.openai.com/v1 \
  --llm-model gpt-4o-mini
```

### 4. Optional REST API & Docker

```bash
cp .env.example .env
docker compose up --build
# GET  http://localhost:8000/health
# POST http://localhost:8000/query  {"question": "...", "session_id": "user-1"}
```

---

## Measured Benchmark Results

Measured locally on `data/sample_corpus.jsonl` (30 Persian technical documents) and `data/eval_queries.jsonl` (30 labeled queries including Arabic-keyboard variants, Persian numerals, colloquial queries, and multi-document queries) using the zero-dependency `hashed-subword-384d` baseline (full JSON in [`benchmarks/results.json`](benchmarks/results.json)):

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.861 | 0.972 | 0.983 | 0.950 | 0.956 | 0.05 | 0.06 |
| `dense` | 0.869 | 0.983 | 0.992 | 0.967 | 0.968 | 0.49 | 0.54 |
| `hybrid` | 0.869 | 0.972 | 0.992 | 0.967 | 0.966 | 0.55 | 0.60 |
| `hybrid_rerank` | 0.861 | 0.972 | 0.992 | 0.950 | 0.959 | 2.94 | 3.12 |

**Observations:**
- Character 3–4 gram subword features in `dense` and `hybrid` improve Recall@5 (`0.983 → 0.992`) and MRR@5 (`0.950 → 0.967`) over pure token-level `bm25` on colloquial Persian queries (e.g., `کاربرا` vs. `کاربران`, `میفرستن` vs. `ارسال`).
- On colloquial queries where exact surface tokens differ, the lightweight `LexicalCoverageReranker` adds slight latency and can under-rank semantic matches compared to neural rerankers; plug in `CrossEncoderReranker("BAAI/bge-reranker-v2-m3")` and `SentenceTransformersEmbedding("BAAI/bge-m3")` to benchmark neural models on the exact same harness.

---

## Project Layout

```text
persian-rag-eval/
├── src/persian_rag/
│   ├── config.py          # Typed env/.env settings for local & API providers
│   ├── preprocessing.py   # Persian normalization, conservative stemmer, tokenizer, char n-grams
│   ├── ingestion.py       # JSONL, CSV (news/KB), and TXT/MD directory loaders
│   ├── chunking.py        # Fixed-size and Persian sentence-aware chunkers
│   ├── embeddings.py      # HashedSubword, OpenAI-compatible API, SentenceTransformers
│   ├── llm.py             # OpenAI-compatible API (OpenAI/llama.cpp/vLLM/Ollama), Extractive fallback
│   ├── retrieval.py       # BM25, portable Dense store, ChromaDB adapter, Hybrid RRF
│   ├── reranker.py        # LexicalCoverageReranker and optional CrossEncoderReranker
│   ├── pipeline.py        # Grounded RAG orchestrator, citations, prompt-injection defense, per-session memory
│   ├── evaluation.py      # Recall@K, MRR@5, nDCG@5, p50/p95 latency evaluation harness
│   ├── cli.py             # ingest / query / eval / chat CLI
│   └── api.py             # Optional FastAPI service
├── data/
│   ├── sample_corpus.jsonl
│   └── eval_queries.jsonl
├── benchmarks/
│   └── results.json
├── tests/                 # 22 GPU-free unit and CLI integration tests
├── Dockerfile
└── docker-compose.yml
```

---

## Development & Testing

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -t . -v
python3 -m compileall -q src tests
```

## License

[MIT](LICENSE)
