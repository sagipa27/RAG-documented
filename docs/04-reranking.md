# 04 — Reranking

> Code: [`rag/reranker.py`](../rag/reranker.py)

## Why the vector ranking is not good enough

A **bi-encoder** (an embedding model) encodes query and document *separately*:

```
vec(query)  ·  vec(document)   →  similarity
```

The document was embedded weeks before your question existed. Its single vector has to represent the entire passage for every possible future query, so it cannot emphasise the part you asked about. Fast, precomputable, and coarse.

A **cross-encoder** reads them *together*, in one forward pass with full attention across both:

```
model("query [SEP] document")  →  relevance score
```

It can notice that the passage mentions your exact entity inside a negation, or that it answers a superficially similar but different question. Far more accurate — and impossible to precompute, since the pair only exists once the query arrives.

| | Bi-encoder | Cross-encoder |
|---|---|---|
| Precompute | yes, offline | no, per query |
| Cost | 1 embed per query | N forward passes per query |
| Scales to | millions | ~10–100 |
| Accuracy | good | much better |
| Role | **recall** (stage 1) | **precision** (stage 2) |

That table *is* the architecture: bi-encoder narrows 1M → 20, cross-encoder orders 20 → 5.

## The impact

Adding a reranker to an existing vector search is typically a bigger quality jump than upgrading the embedding model, and it is a two-line change. **If you do exactly one thing after basic RAG works, do this.**

Why it is so effective: the correct chunk is usually already in your top 20 and just sitting at rank 11, below three plausible-but-wrong neighbours. Recall was never the problem; ordering was.

## The second job: earning "I don't know"

Vector search always returns `k` results — even for a question your corpus cannot answer. Cosine similarity has no useful absolute threshold, so you cannot distinguish "good match" from "least bad match". Every one of those `k` results then gets pasted into the prompt as if it were evidence.

Reranker scores are calibrated enough to threshold:

```python
kept = [d for d, score in scored if score >= settings.relevance_floor]
if not kept:
    return "I don't have enough information in the knowledge base to answer that."
```

That guardrail — refusing *before* the LLM call — removes a large share of RAG hallucinations, and it saves the token spend on questions you were going to answer badly anyway.

### Calibrating the floor is not optional — a worked example

**The scale is model-specific.** The local `ms-marco` cross-encoder emits unbounded **logits** (roughly -11 to +11), not a 0-1 probability. Voyage's `rerank-2.5` returns 0-1. A floor that is sane for one is nonsense for the other.

This repo shipped with `relevance_floor = 0.0` — a reasonable-looking number that is actually "~50% confident" on a logit scale, and far too strict. Sweeping it against `data/golden.json` (22 questions, 9 chunks):

| floor | hit rate | precision@k |
|---|---|---|
| `0.0` | 77% | 77% |
| `-2.0` | 86% | 84% |
| `-4.0` | 91% | 89% |
| **`-8.0`** (default) | **95%** | **79%** |
| no reranker | 100% | 37% |

Read the last row carefully: raw retrieval never misses, but **63% of what it sends the LLM is irrelevant**. The reranker trades a few points of hit rate for more than double the precision. Where you sit on that curve is a product decision — a support bot should prefer recall (low floor), a compliance assistant should prefer refusing (high floor).

The lesson is the method, not the number: `-8.0` is right for *this* model on *this* corpus, and it was found by measuring, not by intuition.

## Choosing a reranker

| Option | Notes |
|---|---|
| `cross-encoder/ms-marco-MiniLM-L-6-v2` (local) | Free, CPU, ~50–200 ms for 20 docs. Default here. |
| `bge-reranker-v2-m3` (local) | Stronger, multilingual, heavier. |
| Voyage `rerank-2.5` (hosted) | Best quality, one network round trip, per-token cost. |
| Cohere Rerank (hosted) | Same shape, mature. |
| **LLM-as-reranker** | Ask a small model to score relevance. Flexible, slowest, most expensive — use only when you need reasoning over the criteria (e.g. "prefer the most recent policy"). |

## Latency budget

Reranking 20 candidates costs 50–200 ms locally, or one API round trip. Generation costs seconds. If the reranker genuinely hurts your p95, lower `retrieval_k` (20 → 12) before you consider removing it.

## Related: compression

A cousin worth knowing — `ContextualCompressionExtractor` doesn't just re-order documents, it *shortens* them, keeping only the query-relevant sentences. Same goal (more signal per token), applied within a document rather than across them. Combine with reranking when your chunks are large.

## Try it

```bash
python main.py inspect "how much notice for parental leave"
```

`inspect` prints stage 1 and stage 2 side by side. Watch documents jump ranks — and run the eval both ways to quantify it:

```bash
python main.py eval data/golden.json
```

Expect **recall@k flat, MRR and precision up**. That pattern is the definition of what a reranker does: it cannot retrieve what stage 1 missed, it can only order what stage 1 found.

---
Next: [05 — Generation & Evaluation](05-generation-and-evaluation.md)
