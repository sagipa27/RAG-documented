# 04 — Reranking

> Code: [`rag/reranker.py`](../rag/reranker.py)

```bash
python main.py inspect "how much notice for parental leave"
```

---

## Start from what you already know

You have built a two-tier lookup before: a cheap, coarse filter that eliminates almost everything, followed by an expensive, exact check on what survives.

- A **bloom filter** in front of a disk read.
- A **database index** narrowing to candidate rows, then the engine evaluating the full `WHERE` clause on each.
- **Broad-phase / narrow-phase** collision detection in a game engine.

Reranking is exactly that pattern. Vector search is the broad phase; the cross-encoder is the narrow phase.

```
1M chunks  ──[bi-encoder: cheap, approximate]──►  20  ──[cross-encoder: costly, accurate]──►  5
```

The reason the pattern exists is always the same: **the accurate test is too expensive to run on everything, and the cheap test is too coarse to trust.** So you run the cheap one to eliminate 99.998%, and spend your accuracy budget on what's left.

---

## Why the vector ranking isn't good enough

A **bi-encoder** (an embedding model) encodes query and document *separately*:

```
vec(query) · vec(document)  →  similarity
```

The document was embedded at ingest, weeks before your question existed. Its single vector must represent the whole passage for every possible future query, so it cannot emphasise the part you asked about. Fast, precomputable, coarse.

A **cross-encoder** reads them *together*, in one forward pass, with attention across both:

```
model("query [SEP] document")  →  relevance score
```

It can notice that the passage mentions your exact entity inside a negation, or that it answers a superficially similar but different question. Far more accurate — and impossible to precompute, because the pair doesn't exist until the query arrives.

| | Bi-encoder | Cross-encoder |
|---|---|---|
| Precompute | yes, offline | no, per query |
| Cost | 1 embed per query | N forward passes per query |
| Scales to | millions | ~10–100 |
| Accuracy | good | much better |
| Role | **recall** (stage 1) | **precision** (stage 2) |

That table *is* the architecture. It's also why the order can't be reversed: you cannot run the accurate model first, because "first" means "on a million documents."

---

## The impact

Adding a reranker to an existing vector search is typically a bigger quality jump than upgrading the embedding model, and it is a two-line change. **If you do one thing after basic RAG works, do this.**

The reason it's so effective: the correct chunk is usually *already in your top 20*, sitting at rank 11 below three plausible-but-wrong neighbours. Recall was never the problem. Ordering was. And ordering is precisely what the bi-encoder is worst at.

---

## The second job: earning "I don't know"

This is the part that has no analogue in ordinary software, and it's worth slowing down for.

Vector search **always returns `k` results.** Ask your corpus a question it cannot answer and you still get 5 chunks back, each with a similarity score, each about to be pasted into the prompt as if it were evidence. There is no "not found" — the API has no way to express it.

And as [doc 01](01-embeddings.md) measured, you cannot threshold your way out: two strings of keyboard mash score `0.243`, `cat`/`dog` scores `0.661`, genuinely equivalent sentences score `0.678`. Cosine similarity has no calibrated scale.

Reranker scores do, because the model was trained to score relevance directly rather than to embed:

```python
kept = [d for d, score in scored if score >= settings.relevance_floor]
if not kept:
    return "I don't have enough information in the knowledge base to answer that."
```

Refusing *before* the LLM call removes a large share of RAG hallucinations, and saves the token spend on questions you were going to answer badly anyway.

### Calibrating the floor is not optional — a worked example

**The scale is model-specific.** The local `ms-marco` cross-encoder emits unbounded **logits** (roughly -11 to +11), not a probability. Voyage's `rerank-2.5` returns 0–1. A floor that's sane for one is nonsense for the other.

This repo originally shipped `relevance_floor = 0.0` — a reasonable-*looking* number that is actually "~50% confident" on a logit scale, and far too strict. Swept against `data/golden.json` (22 questions, 9 chunks):

| floor | hit rate | precision@k |
|---|---|---|
| `0.0` | 77% | 77% |
| `-2.0` | 86% | 84% |
| `-4.0` | 91% | 89% |
| **`-8.0`** (current default) | **95%** | **79%** |
| no reranker | 100% | 37% |

Two things to take from this table.

**First, the last row.** Raw retrieval never misses the answer — but **63% of what it sends the LLM is irrelevant.** The reranker trades a few points of hit rate for more than double the precision.

**Second, where you sit on that curve is a product decision, not a technical one.** A support bot should prefer recall (low floor — better to show something). A compliance assistant should prefer refusing (high floor — better to say nothing than to cite the wrong policy). The same code ships both; only the number differs.

The lesson is the method, not the number: `-8.0` is right for *this* model on *this* corpus, and it was found by measuring. An SE instinct to look up "the correct threshold" has nothing to look up.

---

## Choosing a reranker

| Option | Notes |
|---|---|
| `cross-encoder/ms-marco-MiniLM-L-6-v2` (local) | Free, CPU, ~50–200 ms for 20 docs. Default here. Outputs logits |
| `bge-reranker-v2-m3` (local) | Stronger, multilingual, heavier |
| Voyage `rerank-2.5` (hosted) | Best quality, one round trip, per-token cost. Outputs 0–1 |
| Cohere Rerank (hosted) | Same shape, mature |
| **LLM-as-reranker** | Ask a model to score relevance. Flexible, slowest, most expensive — use when you need *reasoning* over the criteria ("prefer the most recent policy") |

Switching backends means **re-calibrating the floor.** It's derived from the model's output scale, so it does not transfer.

---

## Latency budget

| Stage | Typical |
|---|---|
| Retrieval | ~50 ms |
| **Rerank (20 docs, local CPU)** | **50–200 ms** |
| Generation | ~2 s |

Reranking is a rounding error next to generation. If it genuinely hurts your p95, lower `retrieval_k` (20 → 12) before you consider removing it — you'll lose less quality that way.

---

## Related: compression

A cousin worth knowing. `ContextualCompressionExtractor` doesn't re-order documents, it **shortens** them — keeping only the query-relevant sentences within each chunk. Same goal (more signal per token), applied *within* a document rather than *across* them. Worth combining with reranking when your chunks are large.

---

## Try it

```bash
python main.py inspect "how much notice for parental leave"
```

`inspect` prints stage 1 and stage 2 side by side — no LLM, no API key. Watch documents jump ranks, and watch the floor discard the ones that scored below it.

Then quantify it:

```bash
python main.py eval data/golden.json
```

It runs the golden set twice, with and without reranking. Expect **recall@k flat, precision and MRR up**. That pattern is the definition of what a reranker does: it cannot retrieve what stage 1 missed — it can only order what stage 1 found.

If you want to see the calibration table above regenerate itself, sweep the floor:

```bash
$env:RAG_RELEVANCE_FLOOR="-4.0"; python main.py eval data/golden.json
```

---
Next: [05 — Generation & Evaluation](05-generation-and-evaluation.md)
