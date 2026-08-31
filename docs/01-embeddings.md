# 01 — Embedding Strategies

> Code: [`rag/embeddings.py`](../rag/embeddings.py) · Lab: [`examples/embedding_lab.py`](../examples/embedding_lab.py)

```bash
.venv\Scripts\python.exe examples\embedding_lab.py
```

Every number below is real output from that script. Run it alongside reading.

---

## Start from what you already know

You've used a hash function: text in, fixed-size output, and **similar inputs deliberately produce wildly different outputs** (avalanche effect). That property is what makes hashes useful for integrity and useless for search.

An embedding is the same shape of function — text in, fixed-size numeric output — with the property **inverted**:

| | Hash (`sha256`) | Embedding |
|---|---|---|
| Output | 256 bits | 384–3072 floats |
| Similar inputs → | totally different output | **nearby output** |
| Comparison | equal or not | *degree* of similarity |
| Answers | "is this the same?" | "how close in meaning?" |

That's it. An embedding is a hash that *preserves* similarity instead of destroying it. Everything else in this document follows from that one property.

Measured, from the lab — anchor `"How do I reset my password?"`:

```
cosine   sentence                          note
 1.000   How do I reset my password?       identical - the ceiling
 0.678   I forgot my login credentials     same meaning, ZERO shared content words
 0.530   How do I reset my router?         5 of 6 words shared, different meaning
 0.045   What is the vacation policy?      unrelated
```

Look at rows 2 and 3. A `LIKE '%...%'` query, a Lucene index, any string-matching tool you've written ranks *router* above *credentials* — it shares five words. The embedding ranks it below, because it's about a different thing.

**That inversion is the whole reason vector search exists.** If your users searched with your documents' exact vocabulary, you would not need any of this; you'd need an inverted index, which we also use, in [doc 03](03-retrieval.md).

## Where the intuition comes from

Nobody hand-designed those 384 numbers. The model was trained on hundreds of millions of (query, relevant passage) pairs with an objective that pulls matching pairs together and pushes mismatched pairs apart. After enough of that, "semantic similarity" is just *what the geometry ended up encoding*.

Two consequences a software engineer should internalise early:

1. **There is no spec.** No documentation says how `ERR_5521` relates to `ERR_5522`. You find out by measuring. This is the biggest working-style change from software engineering — behaviour is discovered empirically, not looked up.
2. **The training data is the behaviour.** A model trained on web text has weak intuitions about your internal jargon. That is why domain models (`voyage-code-3`, `voyage-law-2`) beat larger general models on domain corpora.

---

## The trap: scores are relative, never confidence

The instinct to write `if score > 0.8: relevant` is very strong and completely wrong. From the lab:

```
0.678   'How do I reset my password?' vs 'I forgot my login credentials'
0.661   'cat' vs 'dog'
0.243   'asdfghjkl' vs 'zxcvbnm'
0.008   'cat' vs 'quantum chromodynamics'
```

Two genuinely equivalent sentences score `0.678`. `cat`/`dog` — related but not equivalent — scores `0.661`. **Nearly the same number for two very different relationships.** And two strings of keyboard mash score `0.243`, comfortably above zero.

So there is no threshold that separates "relevant" from "irrelevant". Worse, the useful range shifts per model, per corpus, and per query length — a threshold tuned today silently rots.

> **Rule: rank by cosine, never threshold on it.** The "is this relevant enough to answer at all?" decision belongs to the reranker in [doc 04](04-reranking.md), whose scores *are* trained to be comparable across queries. That is not a stylistic preference; it's the reason the reranker earns its place.

For an SE this is the unfamiliar part: you have a number that is meaningful in comparison and meaningless in isolation. Treat it like a sort key, not a measurement.

---

## Choosing a model

| Option | Dims | Cost | When |
|---|---|---|---|
| `all-MiniLM-L6-v2` (local) | 384 | free, CPU | learning, air-gapped, regulated; **this repo's default** |
| `text-embedding-3-small` | 1536 | cheap | solid production default (`RAG_EMBEDDING_BACKEND=openai`) |
| `voyage-3.5` | 1024 | per-token | strongest retrieval benchmarks, multilingual |
| `voyage-code-3`, `voyage-law-2` | 1024+ | per-token | code / legal — domain beats size |
| `text-embedding-3-large` | 3072 | ~6× small | better, rarely by enough to justify 4× the index |

The selection procedure that actually works:

1. Shortlist 2–3 from the **MTEB retrieval** leaderboard.
2. Build a 30-question golden set from *your* corpus ([doc 05](05-generation-and-evaluation.md)).
3. Measure `recall@20` for each. Pick the winner.

Treat the leaderboard as a prior, not an answer — the same way you'd treat a framework benchmark that wasn't run on your workload.

### What dimensions cost you

```
all-MiniLM-L6-v2           384 dims    0.015 GB @ 10k    1.536 GB @ 1000k
text-embedding-3-small    1536 dims    0.061 GB @ 10k    6.144 GB @ 1000k
-3-large                  3072 dims    0.123 GB @ 10k   12.288 GB @ 1000k
```

`n_chunks × dims × 4 bytes`. More dimensions means more RAM, slower search, higher cost — for quality that is real but usually modest. Some models support **Matryoshka truncation**: trained so you can cut a 1024-dim vector to 256 and lose very little. If index size becomes your constraint, try that before switching models.

---

## The four decisions

### 1. Which model
Above. Measure on your corpus.

### 2. Symmetric vs asymmetric
Retrieval is asymmetric: a *short question* must match a *long passage*. Good retrieval models are trained for that, and some require different prefixes for each side (E5 wants `query:` / `passage:`). Omitting them costs 5–15% recall with no error.

In LangChain this is `embed_query` vs `embed_documents`. They are not aliases. Using one where the other belongs is a bug that no test will catch — which is why [`embeddings.py`](../rag/embeddings.py) never exposes a generic `embed()`.

### 3. Normalisation and distance metric
Verified in the lab:

```
dimensions      384
L2 norm         1.000000   <- normalised
```

Unit length means cosine similarity **is** the dot product — faster, and it matches how the model was trained. Your index metric must agree, which is why [`vectorstore.py`](../rag/vectorstore.py) sets `hnsw:space=cosine`. Chroma's default is L2; leaving that default with normalised vectors is a classic silent-degradation bug. Nothing errors. Results just get worse.

You will meet this failure mode repeatedly in AI engineering: **wrong, but not broken.** Build the habit of asserting on quality metrics, because exceptions will not save you.

### 4. What text you actually embed
The highest-leverage decision, and the one most people skip. A chunk from page 40 has no idea what document it's in. So we prepend that context before embedding. Measured, query `"contractor renewal approval"`:

```
bare chunk           0.674   'Renewal requires manager approval.'
+ contextual header  0.732   (source + section prepended)
change: +0.057 (+8%)
```

The chunk never contains the word *contractor* — the header supplies it. Two lines in [`chunking.py`](../rag/chunking.py), an 8% similarity gain on this example, and it costs nothing at query time.

The industrial-strength version is Anthropic's **contextual retrieval**: a cheap LLM writes a one-sentence "where this fits in the document" preamble for every chunk at ingest. Largest reported gains in the literature; highest ingest cost. Our header is the free approximation.

---

## Operational rules

- **Embed once, at ingest. Never per request.** Document vectors don't depend on the query, so they precompute. One query embed per request; N document embeds, ever. Same instinct as a materialised view.
- **Changing the model invalidates the entire index.** Vectors from two models aren't comparable, and mixing them degrades search *with no error*. Classic cache invalidation — except the stale cache returns plausible garbage instead of an obvious miss. [`Settings.collection_name`](../rag/config.py) derives the collection from the model id so the two can never mix.
- **Batch, and fail per batch.** One oversized chunk must not kill 10,000.
- **Cache.** `CacheBackedEmbeddings` avoids re-paying for unchanged documents.

## Try it

```bash
.venv\Scripts\python.exe examples\embedding_lab.py
```

Then add your own sentence pairs to section 1 — especially jargon from a domain you know. Finding a pair the model gets *wrong* teaches you more about embeddings than any amount of reading, and it's exactly the skill you need for step 2 of model selection.

---
Next: [02 — Chunking & Ingestion](02-chunking-and-ingestion.md)
