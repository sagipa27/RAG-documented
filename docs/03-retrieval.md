# 03 — Retrieval

> Code: [`rag/retriever.py`](../rag/retriever.py), [`rag/vectorstore.py`](../rag/vectorstore.py)
> Runnable companion: [`examples/retrieval_lab.py`](../examples/retrieval_lab.py)

Every number in this document is real output from the lab script on this repo's corpus. Run it yourself:

```bash
.venv\Scripts\python.exe examples\retrieval_lab.py
```

`inspect` shows you the *result* of retrieval. The lab shows you the *mechanism* — the actual cosine similarities, the actual BM25 scores, and the fusion arithmetic. If the concepts below feel abstract, run the lab and read them side by side.

---

## 0. What retrieval is actually for

The LLM will answer using whatever text you put in the prompt. It has no way to check whether that text contains the answer. So retrieval has exactly one job:

> **Get the passage that contains the answer into the prompt, and as little else as possible.**

Those are two goals in tension, and they pull in opposite directions:

- Include more → higher chance the answer is in there (**recall**)
- Include less → less noise, less cost, better focus (**precision**)

Almost every retrieval technique in this document exists to buy one of those without paying too much of the other. Once you see that, the pile of acronyms organises itself.

---

## 1. The two-stage principle

This is the single most important idea in the document. Everything else is detail.

```
Stage 1  RECALL     cheap, wide     1M chunks → 20 candidates    (this doc)
Stage 2  PRECISION  costly, narrow       20   →  5 documents     (doc 04)
```

### Why not just ask for 5 directly?

Because **the tool that can search a million documents is not the tool that can rank them well.**

Vector search compares precomputed vectors. That's a dot product — nanoseconds each — so it scales to millions. But the document's vector was computed at ingest, before your question existed, so it's a coarse summary of the whole passage. It's *good enough to tell relevant from irrelevant*, and *not good enough to tell 1st place from 11th*.

A cross-encoder (doc 04) reads query and document together and ranks them properly. But it costs one neural network forward pass per document, so 1M documents is physically impossible.

So you use each for what it's good at:

| | Vector search | Cross-encoder |
|---|---|---|
| Cost per document | ~nothing | one forward pass |
| Can process | millions | ~10–100 |
| Good at | "is this in the right neighbourhood?" | "which of these is best?" |
| Job | **recall** | **precision** |

### What each stage is allowed to get wrong

This asymmetry is what people miss:

- **Stage 1 may include junk.** Stage 2 will delete it. No harm done.
- **Stage 1 may not MISS the answer.** Nothing downstream can recover it. If the right chunk isn't in the 20, it does not matter how good your reranker, your prompt, or your model is — the answer is gone.

Hence: **retrieve wide, then narrow.** `retrieval_k=20`, `final_k=5` in [config.py](../rag/config.py). The 15 you discard are not waste; they're the insurance premium you pay so the right chunk is in the pool.

### The classic beginner failure

```python
retriever = store.as_retriever(search_kwargs={"k": 3})   # ← the bug
```

Three chunks, straight from vector search, straight into the prompt. The answer sits at rank 6, the model never sees it, and it either says "I don't know" or invents something. The developer concludes the LLM is bad and starts prompt-engineering.

**The prompt was never the problem.** This is why [evaluate.py](../rag/evaluate.py) measures recall@k separately from everything else — it tells you which half is broken.

---

## 2. Dense retrieval (vectors) — meaning

Covered in [doc 01](01-embeddings.md); here's what matters at query time.

```python
q = embeddings.embed_query(query)   # 1 call
scores = doc_vectors @ q            # dot product vs the precomputed matrix
```

That's the entire mechanism. Since all vectors are unit-normalised, the dot product *is* cosine similarity.

**What it's good at:** meaning that survives rewording. From the lab, query `"how much time off do I get"`:

```
1. hr-policy.md #1   0.493
2. hr-policy.md #2   0.451
```

The corpus never says "time off" — it says *vacation*. Dense retrieval doesn't care; the concepts live in the same region of the space.

**What it's bad at:** exact strings. Query `"ERR_5521"`:

```
1. it-runbook.md #2   0.336   ← the VPN section, but the WRONG chunk
2. it-runbook.md #1   0.248   ← the chunk that actually contains ERR_5521
```

It got the topic right and the specific chunk wrong. To an embedding model, `ERR_5521` and `ERR_5522` are nearly the same token — both are "a VPN error code". That distinction is precisely what the user asked about.

Also note the absolute numbers: **0.336 is the top score.** Not 0.9. Cosine similarity has no meaningful absolute scale — you cannot write `if score > 0.8` and call it a confidence threshold. This is exactly why the "should I refuse?" decision is made by the reranker in doc 04 and not here.

### ANN indexes

Exact search compares against every vector — O(N), fine at 25 chunks, too slow past ~100k. Real stores use **HNSW**, a layered proximity graph you greedily walk toward the query.

| Knob | Effect |
|---|---|
| `M` | graph connectivity — higher = better recall, more memory |
| `ef_construction` | build-time effort/quality |
| `ef_search` | **query-time effort — your recall/latency dial in production** |

"Approximate" means it can genuinely miss a true neighbour. You trade a few percent of recall for orders of magnitude of speed, and `ef_search` is where you set that exchange rate.

---

## 3. Sparse retrieval (BM25) — exact words

No model, no embeddings, no training. BM25 asks: *how many of the query's words appear in this document, weighting rare words more?*

Three components, each fixing a specific problem:

| Component | What it does | Why |
|---|---|---|
| **Term frequency**, damped | counts occurrences, with diminishing returns | 20 mentions isn't 20× more relevant than 1 |
| **IDF** (inverse document frequency) | rare words score high, common words ~0 | "the" appears everywhere and means nothing; `ERR_5521` appears once and means everything |
| **Length normalisation** | divides out document length | otherwise long documents win by accident |

IDF is the part that makes it shine on identifiers. From the lab:

```
QUERY "ERR_5521":
1. it-runbook.md #1   2.65     ← exactly the right chunk
2. engineering-handbook #0   0.00
3. engineering-handbook #2   0.00
```

Dense put that chunk at rank 2. BM25 puts it at rank 1 with everything else at **exactly zero** — because BM25 is binary at heart: either your term is in the document or it isn't. Where dense retrieval is fuzzy about `5521` vs `5522`, BM25 is absolute.

Those `0.00`s matter conceptually: **BM25 cannot rank what it cannot match.** With no shared terms, it has no opinion at all, and the ordering among the zeros is meaningless tie-breaking. Remember that for §4.

### Where it fails

Same query as before, `"how much time off do I get"`:

```
1. engineering-handbook #5   5.17
2. security-policy.md   #5   2.00
```

That top result is about **on-call rotations**, not vacation. It won because it happens to contain the words *off*, *do*, and *get*. BM25 has no idea "time off" means "vacation" — zero semantic understanding. It matched noise words confidently.

Hold onto this. It's about to cause a real problem.

---

## 4. Hybrid — combining them, and why it isn't free

The case for hybrid: **the two methods fail in complementary ways.** Dense misses exact tokens; sparse misses paraphrase. Classic ensembling conditions.

### Why you can't just add the scores

Look at the units. Dense top score: `0.336`, bounded in [-1, 1]. Sparse top score: `5.17`, unbounded and dependent on corpus statistics. `0.336 + 5.17` is arithmetic on incompatible scales — the sparse leg would dominate every query for no principled reason.

### Reciprocal Rank Fusion

Throw away the scores. Keep only the **ranks**.

```
RRF(d) = Σ over retrievers of   weight / (K + rank_of_d_in_that_list)
```

Ranks are always comparable — "3rd place" means the same thing in both lists. That's the whole trick. Real fusion output from the lab, `"ERR_5521"`, `K=60`, weights 0.6 dense / 0.4 sparse:

```
1. it-runbook.md #1   0.01623 = 0.6/(60+2) + 0.4/(60+1)   [dense #2, bm25 #1]
2. engineering   #0   0.01541 = 0.6/(60+7) + 0.4/(60+2)   [dense #7, bm25 #2]
3. engineering   #3   0.01541 = 0.6/(60+3) + 0.4/(60+8)   [dense #3, bm25 #8]
4. it-runbook.md #2   0.00984 = 0.6/(60+1)                [dense #1, bm25 --]
```

**Read row 1 and row 4 together — that's the entire value of hybrid on one screen.**

- `it-runbook #1` (the chunk that actually contains `ERR_5521`) was dense-rank **2** and sparse-rank **1**. Two votes → fused rank **1**. ✅
- `it-runbook #2` was dense-rank **1**, but sparse had no opinion on it at all. One vote → fused rank **4**.

The chunk both methods liked beat the chunk only one method liked. Hybrid promoted the correct answer over dense's own first choice.

**Why `K=60`?** It compresses the gap between adjacent top ranks: `1/61 = 0.0164` vs `1/62 = 0.0161` — about 2%. Without `K`, rank 1 (`1/1`) would be *twice* rank 2 (`1/2`), and whichever retriever happened to place something first would dominate. `K` says "top-10 finishes are all roughly similar; agreement between lists matters more than any single first place." 60 is from the original paper and rarely needs tuning.

### Hybrid can make things worse — and here it does

Same fusion, the paraphrase query `"how much time off do I get"`:

```
1. engineering #5   0.01608 = 0.6/(60+3) + 0.4/(60+1)   [dense #3, bm25 #1]
...
4. hr-policy.md #1  0.01510 = 0.6/(60+1) + 0.4/(60+16)  [dense #1, bm25 #16]
```

Dense had this **completely right** — `hr-policy #1`, the vacation policy, at rank 1 with 0.493. After fusion it's at **rank 4**, displaced by an on-call chunk that BM25 loved because of the words "off", "do", "get".

**Hybrid retrieval degraded a query that dense had already solved.** The doc used to say hybrid is "usually the second-biggest quality win," and that's true on average — but "on average" is doing real work in that sentence, and your corpus is not the average.

The fix is standard IR hygiene, and its absence is why this looks so bad:

1. **Stopword removal.** *off, do, I, get, how, much* should never have contributed a score. `BM25Retriever` here does no stopword filtering at all.
2. **Tune the weights.** `dense_weight` is a config setting for exactly this reason. Push it toward 0.8 for a prose corpus with conversational queries.
3. **Measure it.** `python main.py eval data/golden.json` with `RAG_HYBRID` on and off. If hybrid doesn't win on your golden set, don't ship it.

> This is the general lesson, and it's more valuable than any individual technique here: **every one of these methods is a bet about your corpus and your users' phrasing.** They are not upgrades you stack. Measure, keep what wins.

### One more trap: tokenisation mismatch

Writing the lab, I lowercased the query before scoring, and every BM25 score came back `0.00`. `BM25Retriever` tokenises documents with a bare `.split()` — no lowercasing — so `err_5521` could never match the indexed `ERR_5521`.

Nothing raised. Nothing logged. The hybrid retriever silently degraded into a dense-only retriever, and every "hybrid vs dense" comparison would have shown no difference — leaving you to conclude hybrid doesn't help. **Query and document must be tokenised identically**, and if your sparse leg returns all zeros, that's the first thing to check.

### Scaling caveat

`BM25Retriever` is in-memory and needs the chunk texts (fine to ~100k chunks — note [main.py](../main.py) re-chunks the corpus on every run to feed it). Past that, use a store with native hybrid search: Elasticsearch, Vespa, Azure AI Search, or Postgres `pgvector` + `tsvector`.

---

## 5. MMR — diversity

Vector search has a structural bias: **things similar to your query are also similar to each other.** So the top 5 can be five phrasings of the same fact — five slots spent on one answer, and the second fact you needed never appears.

MMR picks greedily, one at a time, scoring each candidate on two things instead of one:

```
score(d) = λ · relevance(q, d)  −  (1 − λ) · max similarity(d, already_selected)
           └─── is it good? ───┘    └──── is it NEW? ────┘
```

The second term is a penalty that grows the more a candidate resembles what you've already picked.

| λ | Behaviour |
|---|---|
| `1.0` | pure relevance — identical to plain top-k |
| `0.5` | balanced (default here) |
| `0.0` | pure diversity — ignores the query entirely |

From the lab, query `"password"`:

```
Plain top-5 (λ=1.0)          MMR top-5 (λ=0.5)
1. it-runbook #4             1. it-runbook #4
2. security-policy #7        2. security-policy #2
3. security-policy #2        3. engineering #0      ← promoted by diversity
4. it-runbook #6             4. it-runbook #2       ← promoted by diversity
5. security-policy #4        5. security-policy #4
```

Plain top-k spends slots 2, 3 and 5 on `security-policy` — three chunks from one document, largely restating one policy. MMR keeps the best of them, then spends the freed slots on material from other documents.

Whether that's an improvement **depends entirely on the question.** For "what's the password policy?" the redundancy was harmless. For "what do password rules say across security, IT and engineering?" MMR just saved the answer. That's why it's off by default (`use_mmr=False`) and why the lab prints a reminder to measure rather than assume.

### MMR or reranker — rarely both

They both re-order the candidate pool, but toward different objectives: the reranker maximises *relevance of each document individually*; MMR deliberately demotes relevant documents for being redundant. Run MMR then rerank, and the reranker just undoes MMR's diversification. Run rerank then MMR, and MMR discards the ordering you paid for.

Pick one. On most corpora the reranker wins. MMR earns its place on genuinely redundant corpora — versioned documentation, near-duplicate support tickets, minutes that restate last week's minutes.

---

## 6. Metadata filtering — correctness, not tuning

Everything above is quality tuning; this is a correctness constraint, and it belongs in a different mental category.

```python
retriever.invoke(q, filter={"tenant_id": user.tenant, "acl_groups": {"$in": user.groups}})
```

**Rule 1 — filter inside the store, never in Python afterwards.** Post-filtering fails in two ways: your `k=20` silently becomes `k=3` after unauthorized chunks are stripped (degrading answers with no error), and every new code path is a fresh chance to forget the filter. In-store filtering fails closed; post-filtering fails open.

**Rule 2 — time and version filters matter as much as permissions.** Retrieving the 2019 expense policy produces a wrong answer *with a perfect citation*, which is worse than no answer: it looks verified.

The RAG-specific wrinkle on permissions, worth stating plainly: the retrieved chunk never has to be *displayed* for its contents to reach the user. The LLM reads it and paraphrases it into the answer. A leak arrives fluent, summarised, and stripped of the filename that would have made it obviously unauthorized.

---

## 7. Query transformation — the layer above retrieval

Everything so far assumed the query is a good search string. Often it isn't — real users write "and what about contractors?"

These all run *before* retrieval and rewrite the query text:

| Technique | Mechanism | Use when |
|---|---|---|
| **Rewriting / condensation** | LLM folds chat history into a standalone question: "and what about contractors?" → "What is the vacation policy for contractors?" | **Any multi-turn chatbot.** Non-optional. Without it, follow-up questions retrieve on pronouns and return nothing |
| **Multi-query** | Generate 3 paraphrases, retrieve for each, fuse the union | Short or ambiguous queries |
| **HyDE** | LLM writes a hypothetical *answer*; you embed that instead of the question | Questions phrased very unlike your documents — a fake answer looks more like a passage than a question does |
| **Decomposition** | Split a compound question into sub-questions, retrieve each | "Compare the X and Y policies" |
| **Routing** | Classify the query, pick the right index or tool | Multiple corpora, or deciding RAG vs SQL |

Note that **rewriting is in a different class from the rest.** The others buy recall at the cost of a call. Rewriting fixes a query that is otherwise *unanswerable* — if the retriever sees only "what about contractors?", there's nothing to match. Any conversational RAG system needs it; the rest are optimisations.

[`build_multi_query_retriever()`](../rag/retriever.py) implements the multi-query variant. Each of these costs an LLM call and latency, so turn them on when your eval set says they help.

---

## 8. Putting it together

```
                    user question
                          │
              [7] query transformation ────── rewrite / expand / route
                          │
        ┌─────────────────┴─────────────────┐
   [2] dense (meaning)              [3] BM25 (exact words)
        └─────────────────┬─────────────────┘
                     [4] RRF fusion
                          │
                  [6] metadata filter  ◄── applied IN the store, not after
                          │
                    20 candidates      ◄── STAGE 1 ends: recall
                          │
                 [doc 04] cross-encoder rerank
                          │
                     5 documents       ◄── STAGE 2 ends: precision
                          │
                       the prompt
```

Which knob to reach for, given a symptom:

| Symptom | Likely fix |
|---|---|
| Right chunk never retrieved (low recall@20) | Raise `retrieval_k`; check chunking; try hybrid; better embedding model |
| Retrieved but ranked low (recall OK, MRR low) | Reranking — [doc 04](04-reranking.md) |
| Exact codes/IDs not found | Hybrid on, and verify your tokenisation |
| Top-5 all say the same thing | MMR, or larger chunks |
| Follow-up questions return nothing | Query rewriting |
| Correct-looking answer citing an obsolete document | Metadata/date filtering |
| Answers a question the corpus can't support | Relevance floor — [doc 04](04-reranking.md) |

---

## Try it

```bash
.venv\Scripts\python.exe examples\retrieval_lab.py
```

Then, in the lab script:

1. Change `dense_weight` in the `rrf(...)` call and re-run the "time off" query. Measured on this corpus:

   | `dense_weight` | fused #1 |
   |---|---|
   | 0.6 | `engineering #5` (the on-call chunk — wrong) |
   | 0.8 | `engineering #5` (still wrong) |
   | 0.9 | `hr-policy #2` ✅ |

   One number, and the vacation policy is back on top. Note it's `hr-policy #2`, not dense's own favourite `#1` — `#1` sat at BM25 rank 16, outside `FUSE_DEPTH`, so it only ever collects one vote. Fusion doesn't restore dense's ordering; it produces its own.
2. Add a stopword filter to `sparse_ranking` and watch the same thing happen for a better reason.
3. Set `lam=1.0` in the MMR call and confirm it collapses to plain top-k.

> **A note on the previous version of this doc:** it ended with "set `RAG_HYBRID=false` and watch the exact-code match fall out of the top results." That instruction does not work on this repo. With 9 indexed chunks and `retrieval_k=20`, stage 1 returns the *entire corpus* every time, so nothing can fall out of anything. The lab exists because a demo that can't demonstrate is worse than no demo — it makes you doubt your understanding when the code was at fault.

---
Next: [04 — Reranking](04-reranking.md)
