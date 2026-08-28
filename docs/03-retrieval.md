# 03 — Retrieval

> Code: [`rag/retriever.py`](../rag/retriever.py), [`rag/vectorstore.py`](../rag/vectorstore.py)

## The two-stage principle

```
Stage 1  RECALL     cheap, wide    1M chunks → 20 candidates    (this doc)
Stage 2  PRECISION  costly, narrow      20   →  5 documents     (doc 04)
```

Stage 1's job is **not to lose the answer**. Noise is fine — stage 2 removes it.
Stage 2's job is to **order what survived** correctly.

The most common beginner mistake is doing both at once: plain vector search with `k=3`, then blaming the LLM for an answer that was never in the context. Retrieve wide, then narrow.

## Vector (dense) retrieval

Query → embedding → nearest neighbours by cosine similarity.

Beyond ~100k vectors, exact search is too slow, so stores use **ANN** indexes — usually HNSW, a navigable small-world graph. Knobs worth knowing:

- `M` — graph connectivity. Higher = better recall, more memory.
- `ef_construction` — build-time effort/quality.
- `ef_search` — query-time effort. **This is your recall/latency dial in production.**

ANN is *approximate*: you trade a few percent of recall for orders of magnitude of speed.

## Sparse (BM25) retrieval — do not skip this

BM25 scores by term frequency (damped), weighted by term rarity across the corpus (IDF), normalised by document length. No model, no training, near-instant.

It beats embeddings outright on:

- error codes (`ERR_5521` — embeddings think `ERR_5522` is basically the same thing)
- product SKUs, ticket ids, function names, surnames, acronyms
- rare jargon the embedding model never saw during training

And it loses badly on paraphrase ("time off" vs "vacation policy"), which is exactly where dense wins.

## Hybrid = both, fused by rank

Their failure modes are complementary — the textbook condition for ensembling. Hybrid retrieval is usually the **second-biggest quality win** in a RAG system, after reranking.

Scores are not comparable (cosine ∈ [-1,1] vs unbounded BM25), so never sum raw scores. Use **Reciprocal Rank Fusion**:

```
RRF(d) = Σ over retrievers of  weight / (k_const + rank_i(d))
```

Only ranks matter → scale-free and robust. A document ranked well by both wins; one ranked well by a single leg still gets through. That is what `EnsembleRetriever` does with `weights=[0.6, 0.4]`.

> **Scaling caveat.** `BM25Retriever` here is in-memory and needs the chunk texts (fine to ~100k chunks). Past that, use a store with native hybrid search — Elasticsearch, Vespa, Azure AI Search, or Postgres `pgvector` + `tsvector`.

## MMR — diversity

Vector search loves near-duplicates: your top 5 can be five versions of the same paragraph, burning context and hiding the second fact you needed. Maximal Marginal Relevance greedily picks documents maximising

```
λ · relevance(q, d) − (1 − λ) · max similarity(d, already_selected)
```

`λ=1` is pure relevance, `λ=0` pure diversity, `0.5` a reasonable middle. **Use MMR or a cross-encoder reranker, rarely both** — they optimise different things and tend to fight. MMR earns its place on redundant corpora (versioned docs, near-duplicate tickets).

## Metadata filtering — correctness, not tuning

```python
retriever.invoke(q, filter={"tenant_id": user.tenant, "acl_groups": {"$in": user.groups}})
```

Two rules:

1. Filter **inside the store**, never in Python afterwards. Post-filtering silently shrinks your k, and any code path that forgets it leaks data.
2. Date/version filters matter as much as permissions: retrieving the 2019 policy is a wrong answer with a perfect citation.

## Query transformation — the layer above retrieval

Real user queries are bad search queries. All of these are cheap with a small model (`claude-haiku-4-5`):

| Technique | What it does | Use when |
|---|---|---|
| **Rewriting / condensation** | Resolve pronouns + chat history into a standalone question | **Any multi-turn chatbot.** Skipping this is why "and what about contractors?" returns nothing |
| **Multi-query** | Generate 3 paraphrases, retrieve each, fuse | Short or ambiguous queries |
| **HyDE** | LLM hallucinates a plausible *answer*, you embed that | Questions phrased very unlike your documents |
| **Decomposition** | Split compound questions into sub-questions | "Compare X and Y policies" |
| **Routing** | Pick the right index/tool per query | Multiple corpora, or RAG-vs-SQL |

`build_multi_query_retriever()` implements the multi-query variant. Each costs a call and latency — turn them on when your eval set says they help.

## Try it

```bash
python main.py inspect "what is the VPN error code for expired certificates"
```

Then set `RAG_HYBRID=false`, re-run, and watch the exact-code match fall out of the top results.

---
Next: [04 — Reranking](04-reranking.md)
