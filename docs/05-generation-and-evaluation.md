# 05 — Generation & Evaluation

> Code: [`rag/chain.py`](../rag/chain.py), [`rag/evaluate.py`](../rag/evaluate.py)

## Part 1 — Grounded generation

Everything upstream exists to make this step's context small and relevant. **Generation quality is capped by retrieval quality**: no prompt rescues context that does not contain the answer.

### The four prompt rules that matter

1. **Ground explicitly.** "Answer only from the context." Without it the model blends context with parametric memory and produces confident, uncited, occasionally-about-a-different-product answers.
2. **License the refusal.** Explicitly permit "I don't know", with exact wording. Models strain to produce *something*, and that something is a hallucination.
3. **Require citations.** One per claim, numbered. Not decoration: it makes answers auditable, makes hallucination visible to the reader, and is usually a compliance requirement.
4. **Structure the context.** Number and label every document — the model cannot cite what it cannot address.

See `SYSTEM_PROMPT` in [`chain.py`](../rag/chain.py) for the implementation.

### Temperature 0

RAG answering is extraction and synthesis, not writing. The same question should give the same answer tomorrow.

### "Lost in the middle"

Long-context models attend most reliably to the **start and end** of the context; the middle is weakest. With 5 well-reranked documents this barely matters. With 20 it does — interleave by rank so the strongest documents sit at both ends.

### Model choice

The provider is a setting (`RAG_LLM_PROVIDER`), not a hard dependency — `build_llm()` returns the same `BaseChatModel` either way, so the prompt, chain and evaluator are untouched when you switch. That is what makes "run the golden set against both vendors and compare" a config change instead of a rewrite.

| Role | OpenAI | Anthropic |
|---|---|---|
| Default answering model | `gpt-4.1` | `claude-sonnet-5` |
| Hard multi-doc reasoning; LLM **judge** | `o3` / `gpt-4.1` | `claude-opus-5` |
| Cheap pre/post steps (rewriting, routing) | `gpt-4.1-mini` | `claude-haiku-4-5` |

Note that generation and embeddings are chosen **independently**. Running OpenAI for generation with local offline embeddings is a perfectly sensible enterprise setup: the expensive, quality-critical call goes to a vendor, while the corpus never leaves your infrastructure.

### Return a trace, not a string

`RagAnswer` carries the answer, the source documents and diagnostics. In production, also log: query, retrieved chunk ids, rerank scores, per-stage latency, token counts. **Without that trace you cannot debug a bad answer**, because you cannot tell whether retrieval or generation failed.

## Part 2 — Evaluation

### The rule

You cannot tune RAG by vibes. Chunk size, `k`, hybrid weights, reranker choice — each is a hypothesis, and each can help on one corpus and hurt on another. Build a golden set of 30–50 real questions with known answer locations **before** tuning anything. It costs a couple of hours and it is the difference between improving the system and randomly perturbing it.

Format (see [`data/golden.json`](../data/golden.json)):

```json
[{"question": "How many vacation days do employees get?",
  "relevant_sources": ["hr-policy.md"]}]
```

### Measure the two halves separately

When an answer is wrong, exactly one of two things happened:

- **(a)** the right chunk was never retrieved → retrieval problem → fix chunking / embeddings / hybrid / k
- **(b)** it was retrieved and the model fumbled it → generation problem → fix the prompt / model / context ordering

Different fixes, so measure them apart. Most teams that are "stuck on hallucinations" actually have a retrieval problem.

### Retrieval metrics (no LLM needed — cheap, deterministic, run in CI)

| Metric | Question it answers | Diagnoses |
|---|---|---|
| **Recall@k** | Did the right chunk appear in the top k at all? | Stage 1. Low recall@20 → nothing downstream can save you |
| **Precision@k** | How much of what we sent was relevant? | Wasted context / cost |
| **MRR** | 1/rank of the first correct doc | Stage 2 — ordering, i.e. reranking |
| **Hit rate** | Any correct doc at all? | Coarse smoke test |

The clean experiment: run `eval` with and without the reranker. **Recall@k should stay flat while MRR and precision rise.** That is the reranker's job, made visible.

### Generation metrics (need an LLM judge)

| Metric | Question |
|---|---|
| **Faithfulness** | Is every claim supported by the retrieved context? ← *the hallucination metric; watch this above all others* |
| **Answer relevance** | Does it address the question asked? |
| **Context relevance** | Was the retrieved context on-topic? |
| **Citation accuracy** | Do the cited numbers actually support the claims? |

RAGAS implements these; `evaluate.py` keeps a dependency-free sketch (`FAITHFULNESS_PROMPT`) so you can see what is being measured. Judge with a strong model, **never** with the same prompt that generated the answer, and spot-check the judge against human labels before trusting its numbers.

### The experiment log

Change one setting → re-run → record `(fingerprint, recall@k, MRR, latency, cost)`. `Settings.fingerprint()` gives you a stable id for the retrieval-relevant configuration. That CSV is your evidence when someone asks why `chunk_size` is 1000.

### Online signals

Offline metrics drift from reality. In production also track: thumbs up/down, refusal rate (a spike means an index or ingest break), "no results" rate, p95 latency per stage, and cost per query.

---
Next: [06 — Production Checklist](06-production-checklist.md)
