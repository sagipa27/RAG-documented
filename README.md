# Enterprise RAG with LangChain — a system you can read

A small but production-shaped Retrieval-Augmented Generation system, written to be **studied**. Every module is heavily commented with *why* the design is what it is, `docs/` contains prose walkthroughs, and `examples/` contains runnable labs that print the actual numbers behind each claim.

**Written for a software engineer moving into AI engineering.** The docs lean on what you already know — hashes, indexes, ETL, caches, two-tier lookups, test suites — and are explicit about the places where those instincts *break*. The recurring theme, and the hardest adjustment: in this stack, **broken things do not throw. They return a fluent, confident, wrong answer.**

## The pipeline

```
                    ┌──────────────── INGEST (offline, batch) ────────────────┐
   documents  ──►   load  ──►  chunk  ──►  embed  ──►  upsert into vector index
                    └─────────────────────────────────────────────────────────┘

                    ┌──────────────── QUERY (online, per request) ────────────┐
   question   ──►  embed query
                     │
                     ├─► dense (vector)  ─┐
                     │                    ├─► RRF fusion ─► 20 candidates   ◄ RECALL
                     └─► sparse (BM25)   ─┘
                                             │
                                   cross-encoder rerank ─► 5 documents      ◄ PRECISION
                                             │
                                   relevance floor ──► nothing? refuse
                                             │
                                   grounded prompt ─► Claude ─► answer + citations
                    └─────────────────────────────────────────────────────────┘
```

The single most important idea in this repo: **retrieval is two stages with two different goals.** Stage 1 is cheap and wide and must not lose the answer. Stage 2 is expensive and narrow and must order what survived. Doing both at once (`k=3` vector search) is the most common way RAG systems fail.

## Quick start

**Python 3.11 or 3.12 required.** `torch` (via `sentence-transformers`) has no 3.14 wheels, and `langchain-voyageai` caps at ≤3.13.

```bash
python -m venv .venv && .venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

```bash
copy .env.example .env
```

Then put your key in `.env`. Defaults are `RAG_LLM_PROVIDER=openai` with `OPENAI_API_KEY`; set `RAG_LLM_PROVIDER=anthropic` + `ANTHROPIC_API_KEY` to switch — no code change.

**Only `ask` needs a key.** `ingest`, `inspect` and `eval` run fully offline: embeddings and reranking default to local models. Generation and embeddings are configured independently on purpose.

```bash
python main.py ingest
```

```bash
python main.py inspect "what does ERR_5521 mean"
```

```bash
python main.py ask "how much notice do I need to give before parental leave?"
```

```bash
python main.py eval data/golden.json
```

## Commands

| Command | What it does |
|---|---|
| `ingest` | Load `data/corpus/` → chunk → embed → index (idempotent) |
| `status` | Index health: collection, model, chunk count, config fingerprint |
| `inspect "q"` | **The learning command.** Prints stage 1 vs stage 2 side by side. No LLM, no API key |
| `ask "q"` | Full pipeline: retrieve → rerank → grounded answer with citations |
| `eval golden.json` | Recall@k / precision@k / MRR, with and without the reranker |

## Labs

Each lab prints the *mechanism* rather than the result — real scores, real arithmetic, computed on this corpus. None of them need an API key, and none of them write to your index.

| Lab | What it shows |
|---|---|
| `examples/embedding_lab.py` | Cosine similarity tracking meaning instead of shared words; why a score is never a confidence; the measured +8% from contextual headers; index size math |
| `examples/chunking_lab.py` | Chunk size vs answer survival — including a chunk that ranks **first** and does not contain the answer |
| `examples/retrieval_lab.py` | Dense and BM25 scores side by side, and the RRF fusion arithmetic term by term |

```bash
.venv\Scripts\python.exe examples\embedding_lab.py
```

## Comment legend

The source is annotated for the [Better Comments](https://marketplace.visualstudio.com/items?itemName=aaron-bond.better-comments) plugin, so the colour of a comment tells you how to read it:

| Tag | Colour | Meaning |
|---|---|---|
| `#*` | green | **The insight.** Why this design, not what the code does. The teaching payload |
| `#!` | red | **The trap.** A silent failure — nothing raises, results just get worse |
| `#?` | blue | An open decision, or code you would add in production |
| `# TODO:` | orange | A known, deliberate gap in this implementation |

`#!` is the one to pay attention to. Almost every hard bug in a RAG system is *wrong but not broken*: a mismatched distance metric, a tokenisation mismatch, an ACL filter applied one step too late. None of them throw.

## Read the code in this order

| File | The lesson |
|---|---|
| [`rag/config.py`](rag/config.py) | Why every knob lives in one reproducible place — and how the collection name prevents querying an index with the wrong embedding model |
| [`rag/ingest.py`](rag/ingest.py) | The offline loop; idempotency, metadata, ACLs, observability |
| [`rag/chunking.py`](rag/chunking.py) | Chunk size, overlap, recursive splitting, contextual headers |
| [`rag/embeddings.py`](rag/embeddings.py) | Embedding strategy, symmetric vs asymmetric, normalisation |
| [`rag/vectorstore.py`](rag/vectorstore.py) | ANN indexes, distance metrics, filtered retrieval |
| [`rag/retriever.py`](rag/retriever.py) | Two-stage retrieval, hybrid dense+BM25, RRF, MMR, query rewriting |
| [`rag/reranker.py`](rag/reranker.py) | Cross-encoders, and earning the right to say "I don't know" |
| [`rag/chain.py`](rag/chain.py) | Grounded generation, citations, traceable results |
| [`rag/evaluate.py`](rag/evaluate.py) | Measuring retrieval and generation separately |

## Docs

1. [Embedding Strategies](docs/01-embeddings.md) — *an embedding is a hash that preserves similarity instead of destroying it*
2. [Chunking & Ingestion](docs/02-chunking-and-ingestion.md) — *it's ETL, except the schema is a paragraph boundary*
3. [Retrieval — two-stage, dense, BM25, hybrid/RRF, MMR, filtering, query transformation](docs/03-retrieval.md) ← the long one, with worked numbers
4. [Reranking — the highest-leverage component](docs/04-reranking.md) — *bloom filter then disk read, applied to search*
5. [Generation & Evaluation](docs/05-generation-and-evaluation.md) — *tests are binary; this is a distribution you track*
6. [Production Checklist](docs/06-production-checklist.md) — *what breaks when a model is in the request path*

## Suggested experiments

Each one is a config change in `.env` plus a re-run — that is the point of having a config object.

| Change | What to observe |
|---|---|
| `RAG_CHUNK_SIZE=300` then re-ingest | Retrieved fragments lose the context that made them answers |
| `RAG_HYBRID=false` | Run `eval` both ways. On this small corpus hybrid barely moves — and in [docs/03](docs/03-retrieval.md) it actively *hurts* one query. Verify, don't assume |
| `RAG_RERANKER_BACKEND=none` | `eval` shows recall@k unchanged but MRR and precision drop |
| `RAG_FINAL_K=15` | More context, slower, more expensive — and often *worse* answers |
| `RAG_RELEVANCE_FLOOR=0.0` | Too strict for this reranker: hit rate falls 95% → 77%. See the calibration table in [docs/04](docs/04-reranking.md) |

Record `(fingerprint, recall@k, MRR)` for each. That log is how RAG is actually tuned.

## What this is not

Deliberately out of scope, and covered as prose in [docs/06](docs/06-production-checklist.md): multi-tenancy, real ACL enforcement, incremental re-ingest, prompt caching, semantic caching, blue/green index rebuilds, agentic retrieval.
