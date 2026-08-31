# 05 — Generation & Evaluation

> Code: [`rag/chain.py`](../rag/chain.py), [`rag/evaluate.py`](../rag/evaluate.py)

---

# Part 1 — Grounded generation

## The one thing to internalise

**Generation quality is capped by retrieval quality.** The model answers from whatever text you put in the prompt, and it has no way to check whether that text contains the answer. No prompt rescues context that doesn't hold the answer.

For someone arriving from software engineering, the useful reframe is: the LLM is not a knowledge source here, it's a **formatter with reading comprehension.** Everything upstream — chunking, embedding, retrieval, reranking — exists to hand it the right paragraph. This step turns that paragraph into a sentence with a citation.

If you remember one debugging heuristic: *when the answer is wrong, look at the retrieved context first.* It's wrong there far more often than in the prompt.

## The four prompt rules that matter

See `SYSTEM_PROMPT` in [`chain.py`](../rag/chain.py).

**1. Ground explicitly.** "Answer only from the context." Without it, the model blends your documents with what it absorbed in training, and you get confident, uncited answers that are occasionally about a *different company's* policy.

**2. License the refusal.** Explicitly permit "I don't know", with exact wording. Models strain to be helpful, and an unhelpful truth loses to a helpful fabrication unless you say otherwise.

**3. Require citations.** One per claim, numbered. Not decoration — it makes answers auditable, makes hallucination visible to the reader, and is usually a compliance requirement.

**4. Structure the context.** Number and label every document. The model cannot cite what it cannot address:

```
--- Document [1] (source: hr-policy.md > Parental Leave) ---
```

## Temperature 0

RAG answering is extraction and synthesis, not writing. You want the same question to give the same answer tomorrow.

Worth being precise, since this is a common misconception: **temperature 0 gives you *near*-determinism, not a guarantee.** Floating-point non-associativity in batched GPU inference means identical inputs can still produce different outputs occasionally. Providers also update models behind stable aliases.

This is a real adjustment coming from software engineering. You cannot write:

```python
assert answer == "Employees must give 30 days notice."   # will flake
```

Your assertions have to target properties that survive rewording — did it cite document 2, does it contain "30 days", did it refuse — which is what Part 2 is about.

## "Lost in the middle"

Long-context models attend most reliably to the **start and end** of the context; the middle is weakest. With 5 well-reranked documents this barely matters. With 20 it does — interleave by rank so the strongest documents sit at both ends.

Note this is another argument for reranking hard rather than stuffing context: `final_k=5` isn't only about cost.

## Model choice

The provider is a setting (`RAG_LLM_PROVIDER`), not a hard dependency — [`build_llm()`](../rag/chain.py) returns the same `BaseChatModel` either way, so the prompt, chain and evaluator are untouched when you switch. Same instinct as coding against an interface rather than a concrete class, and here it pays off specifically because it makes "run the golden set against both vendors" a config change.

| Role | OpenAI | Anthropic |
|---|---|---|
| Default answering model | `gpt-4.1` | `claude-sonnet-5` |
| Hard multi-doc reasoning; LLM **judge** | `o3` / `gpt-4.1` | `claude-opus-5` |
| Cheap pre/post steps (rewriting, routing) | `gpt-4.1-mini` | `claude-haiku-4-5` |

Generation and embeddings are chosen **independently**. OpenAI for generation with local offline embeddings is a perfectly sensible enterprise setup: the quality-critical call goes to a vendor, the corpus never leaves your infrastructure.

## Return a trace, not a string

`RagAnswer` carries the answer, the source documents, and diagnostics. In production also log: query, retrieved chunk ids, rerank scores, per-stage latency, token counts.

**Without that trace you cannot debug a bad answer**, because you cannot tell which stage failed. This matters more than in ordinary software: you can't set a breakpoint inside the model. The trace is your only observability, so it has to be built in from the start rather than added when something breaks.

---

# Part 2 — Evaluation

## The mindset shift

This is the biggest one in the transition, so it's worth stating bluntly.

In software engineering, tests are **binary and stable**. A function returns 4 or it doesn't. A test that passes today passes tomorrow. You add a test when you fix a bug, and green means done.

In AI engineering, quality is a **distribution, and you track its aggregate.** No single answer proves anything. "Did this change help?" is only answerable as "recall@20 went from 84% to 91% across 40 questions." Every change is a hypothesis; the golden set is the experiment.

| | Unit tests | RAG evaluation |
|---|---|---|
| Result | pass / fail | a score |
| Goal | 100% green | *better than the last run* |
| One failure means | a bug | possibly nothing |
| Run when | every commit | every retrieval/chunking change |
| Regression | a broken build | a number went down |

You cannot tune RAG by vibes. Chunk size, `k`, hybrid weights, reranker choice — each helps on one corpus and hurts on another. **Build a golden set of 30–50 real questions before tuning anything.** It costs a couple of hours and it's the difference between improving the system and randomly perturbing it.

Format ([`data/golden.json`](../data/golden.json), 22 cases here — a real one should be larger):

```json
[{"question": "How many vacation days do employees get?",
  "relevant_sources": ["hr-policy.md"]}]
```

Keep it in version control. It is test data, and it belongs next to the code it measures.

## Measure the two halves separately

When an answer is wrong, exactly one of two things happened:

- **(a)** the right chunk was never retrieved → **retrieval problem** → fix chunking / embeddings / hybrid / `k`
- **(b)** it was retrieved and the model fumbled it → **generation problem** → fix prompt / model / context ordering

Completely different fixes, so measure them apart. **Most teams "stuck on hallucinations" actually have a retrieval problem** and are rewriting prompts to fix it.

## Retrieval metrics — cheap, deterministic, CI-able

No LLM needed, so these run in seconds and cost nothing. Start here.

| Metric | Question it answers | Diagnoses |
|---|---|---|
| **Recall@k** | Did the right chunk appear in the top k *at all*? | Stage 1. Low recall@20 → nothing downstream can save you |
| **Precision@k** | How much of what we sent was relevant? | Wasted context and tokens |
| **MRR** | 1/rank of the first correct doc | Stage 2 — ordering, i.e. reranking |
| **Hit rate** | Any correct doc at all? | Coarse smoke test |

The clean experiment, built into the CLI:

```bash
python main.py eval data/golden.json
```

It runs the golden set with and without reranking. Real output from this repo:

```
--- with reranker ---           --- without reranker ---
  hit rate     95.45%             hit rate    100.00%
  recall@k     95.45%             recall@k    100.00%
  precision@k  78.94%             precision@k  37.27%
  MRR           0.955             MRR           1.000
```

Precision more than doubles: 37% → 79%. Without the reranker, **63% of what reaches the LLM is irrelevant.**

Two honest caveats, because reading eval output critically is the skill:

1. `MRR 1.000` without the reranker is an artifact of scale — with 9 chunks and `final_k=5`, the right document is almost always already at rank 1, so there's no ordering left to fix. On a real corpus you'd see MRR rise with reranking, not fall.
2. Hit rate *drops* (100% → 95%) because the relevance floor discards borderline-but-correct chunks. That's the deliberate trade in [doc 04](04-reranking.md), not a bug.

A metric that looks bad is sometimes the system working as designed, and a metric that looks perfect is sometimes your test set being too easy. Interrogate both.

## Generation metrics — need an LLM judge

| Metric | Question |
|---|---|
| **Faithfulness** | Is every claim supported by the retrieved context? ← *the hallucination metric; watch this above all others* |
| **Answer relevance** | Does it address the question asked? |
| **Context relevance** | Was the retrieved context on-topic? |
| **Citation accuracy** | Do the cited numbers actually support the claims? |

RAGAS implements these; [`evaluate.py`](../rag/evaluate.py) keeps a dependency-free sketch (`FAITHFULNESS_PROMPT`) so you can see what's being measured rather than importing a black box.

Using a model to grade a model deserves scepticism, so: judge with a **strong** model, **never** with the same prompt that generated the answer, and **spot-check the judge against human labels** before trusting its numbers. A judge is an instrument, and instruments need calibration.

## The experiment log

Change one setting → re-run → record `(fingerprint, recall@k, MRR, latency, cost)`.

`Settings.fingerprint()` gives a stable id for the retrieval-relevant configuration — `364c8c53de` in the runs above. Change chunk size and it changes; change `llm_model` and it doesn't, because that doesn't affect retrieval.

That CSV is your evidence when someone asks why `chunk_size` is 1000. It's also the closest thing you get to a commit history for quality.

## Online signals

Offline metrics drift from reality. In production also track:

- thumbs up/down, wired to the trace id so bad answers are reproducible
- **refusal rate** — a spike means the index or ingest broke, and it's your best early alarm
- "no results" rate, p95 latency per stage, cost per query

---

## Try it

```bash
python main.py eval data/golden.json
```

Then run the loop that *is* AI engineering: change exactly one thing in `.env`, re-ingest if it's an ingest-time setting, re-run eval, and write down both numbers.

| Change | Re-ingest? | Watch |
|---|---|---|
| `RAG_CHUNK_SIZE=300` | yes | recall — fragments lose the context that made them answers |
| `RAG_HYBRID=false` | no | whether hybrid was helping *your* corpus at all |
| `RAG_RERANKER_BACKEND=none` | no | precision collapse |
| `RAG_RELEVANCE_FLOOR=0.0` | no | hit rate 95% → 77% |

Add a question to `data/golden.json` every time you find a query the system gets wrong. That's the RAG equivalent of writing a regression test for a bug — and it's the habit that compounds fastest.

---
Next: [06 — Production Checklist](06-production-checklist.md)
