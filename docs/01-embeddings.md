# 01 — Embedding Strategies

> Code: [`rag/embeddings.py`](../rag/embeddings.py)

## The one-sentence version

An embedding model maps text to a vector such that *similar meaning → nearby vectors*, which lets you search a corpus by meaning instead of by keyword.

## Why this is the foundation

Every retrieval decision downstream inherits the geometry of your embedding space. If two things that should be close are far apart, no reranker, no clever prompt and no bigger LLM will fix it — the candidate never enters the pipeline.

## Bi-encoders (what "embeddings" means here)

```
embed("How do I reset my password?")  ->  [0.021, -0.114, ... ]   (384–2048 floats)
embed("I forgot my login credentials") ->  [0.019, -0.108, ... ]   ← close by
```

Query and document are encoded **independently**. That independence is the whole value proposition: you embed a million documents once, offline, and at query time you only embed the query. It is also the weakness — the document vector was computed before your question existed, so it cannot emphasise the part you care about. That is what reranking (doc 04) fixes.

## Choosing a model

| Option | Dims | Cost | When |
|---|---|---|---|
| `all-MiniLM-L6-v2` (local) | 384 | free, CPU | learning, air-gapped/regulated, small corpora |
| `text-embedding-3-small` (hosted) | 1536 | per-token, cheap | solid production default; `RAG_EMBEDDING_BACKEND=openai` |
| `voyage-3.5` (hosted) | 1024 | per-token | strongest retrieval benchmarks, multilingual |
| `voyage-code-3`, `voyage-law-2` | 1024+ | per-token | code / legal corpora — domain beats size |
| `text-embedding-3-large` | 3072 | ~6x small | better than `-3-small`, rarely by enough to justify the index size |

Selection procedure that actually works:

1. Shortlist 2–3 from the **MTEB retrieval** leaderboard.
2. Build a 30-question golden set from *your* corpus (doc 05).
3. Measure `recall@20` for each. Pick the winner.

Leaderboard rank is a prior, not an answer. Domain vocabulary flips results routinely.

## The four decisions

### 1. Dimensionality
More dimensions ≈ more nuance, but linearly more storage and slower search. 384 dims × 1M chunks ≈ 1.5 GB; 3072 dims ≈ 12 GB. Some models support **Matryoshka truncation** — trained so you can cut a 1024-dim vector to 256 and lose very little. Cheap lever if your index is the bottleneck.

### 2. Symmetric vs asymmetric
Retrieval is asymmetric: a short question must match a long passage. Some models require prefixes (`query:` / `passage:`); omitting them costs 5–15% recall silently. In LangChain this maps to `embed_query` vs `embed_documents` — **never** call one where the other belongs.

### 3. Normalisation and distance metric
Normalise to unit length, then cosine similarity == dot product. Your index metric must match: we set `hnsw:space=cosine` in [`vectorstore.py`](../rag/vectorstore.py). Normalised vectors searched with L2 is a classic silent-degradation bug — nothing errors, results just get worse.

### 4. What text you actually embed
The highest-leverage decision, and the one people skip. A bare chunk from page 40 has no idea what document it is in. We prepend source + section before embedding:

```
[Source: hr-policy.md | Section: Contractor Renewals]
Renewal requires manager approval.
```

Now it matches "contractor renewal approval" — a query that shares *zero* words with the original chunk. Two lines of code, often worth more than a model upgrade. The full-fat version is Anthropic's **contextual retrieval**: an LLM writes a one-sentence situating preamble per chunk at ingest time.

## Operational rules

- **Embed once, at ingest.** Never per request.
- **Changing the model invalidates the index.** Vectors from two models are not comparable; mixing them degrades search without any error. We defend against this by deriving the collection name from the model id — see `Settings.collection_name`.
- **Batch, and handle failures per batch.** One oversized chunk should not fail 10,000.
- **Cache.** `CacheBackedEmbeddings` avoids re-paying for unchanged documents on re-ingest.

## Try it

```bash
python main.py status
```

Then set `RAG_EMBEDDING_BACKEND=openai` in `.env`, re-run `ingest`, and note that a *new collection* is created rather than the old one being corrupted — the guarantee from `Settings.collection_name`. Run `eval` against both and compare: that is the only way to know whether the hosted model is worth its cost on your corpus.

---
Next: [02 — Chunking & Ingestion](02-chunking-and-ingestion.md)
