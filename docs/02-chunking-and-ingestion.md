# 02 — Chunking & Ingestion

> Code: [`rag/chunking.py`](../rag/chunking.py), [`rag/ingest.py`](../rag/ingest.py) · Lab: [`examples/chunking_lab.py`](../examples/chunking_lab.py)

```bash
.venv\Scripts\python.exe examples\chunking_lab.py
```

Every number below is real output from that script.

---

## Start from what you already know

This is an **ETL pipeline**. Extract from source systems, transform (clean, split, enrich), load into a store. You have built these before, and almost all of your instincts transfer: idempotency, batching, schema, backfills, monitoring.

Two things are genuinely different, and both are about **failure being invisible**:

1. **The "schema" is a paragraph boundary.** There's no `NOT NULL` to violate. Cut a sentence in half and every downstream component still runs happily, returning confident answers built on half a sentence.
2. **Bad output is indistinguishable from good output at runtime.** A broken ETL job usually throws or produces obviously wrong rows. A broken ingest produces *plausible* chunks, and you find out from a user reporting a weird answer three weeks later.

So the engineering emphasis shifts: less on exception handling, more on **counting things and asserting on the counts**.

---

## Two loops, different clocks

```
INGEST  (offline, batch, minutes–hours)   load → clean → chunk → embed → upsert
QUERY   (online, per user, milliseconds)  embed query → retrieve → rerank → generate
```

**Design rule: anything that does not depend on the query belongs in the ingest loop.** Same reasoning as precomputing an aggregate table instead of computing it per request. Most RAG latency and cost problems are work that drifted into the query loop.

---

## Why chunk at all

Two independent reasons — and conflating them leads to bad sizes:

1. **Retrieval precision.** One embedding is one point in space. Embed 50 pages and you get the average meaning of 50 pages, which is close to nothing in particular.
2. **Context budget.** Retrieved text goes into every prompt and is paid for every time.

## The trade-off, measured

The lab chunks the real corpus at four sizes and then asks the only question that matters — *does the top-ranked chunk actually contain the complete answer?* Question: "how much notice is required before parental leave" (the corpus says "at least 30 days"):

```
chunk_size  best cosine   answer complete?   winning chunk
       200        0.651       NO - severed   Parental leave may be taken in up to three s...
       500        0.652                YES   ## Parental Leave  Primary caregivers receiv...
      1000        0.595                YES   # Acme Corp - People Policy Handbook  ## Pai...
      2000        0.570                YES   # Acme Corp - People Policy Handbook  ## Pai...
```

**Read the first row carefully — it's the whole lesson.** At `chunk_size=200`, the winning chunk has the *highest similarity score of any configuration* (0.651) and **does not contain the answer**. The sentence carrying "30 days" was cut in half. Retrieval looks like it succeeded. Your metrics look fine. The LLM receives a chunk about parental leave that simply lacks the number, and either refuses or guesses.

Now read the score column downward: `0.651 → 0.652 → 0.595 → 0.570`. Similarity *falls* as chunks grow. That's dilution — a bigger chunk covers more topics, so its single vector is a blurrier average and matches any specific query less sharply.

Put the two together and you have the actual trade-off:

| | Small chunks | Large chunks |
|---|---|---|
| Similarity scores | higher (sharper vectors) | lower (diluted) |
| Answer completeness | **at risk of severing** | safe |
| Tokens per retrieved doc | few | many |
| Rows in the index | many | few |

Small chunks *rank better while being less useful*. That's the trap, and it's why you cannot tune chunk size by looking at similarity scores — you have to measure end-to-end recall ([doc 05](05-generation-and-evaluation.md)).

**Start at 800–1200 characters with 10–20% overlap for prose.** Then measure. This is an empirical parameter; its best value depends on your documents, not on best practice.

### What size costs you

```
chunk_size  chunks  avg chars   overlap cost
       200      41        200   +15% stored text
       500      21        390   +15% stored text
      1000       9        854   +7% stored text
      2000       4       1851   +4% stored text
```

41 rows vs 4 for the same 7,150 characters. At a million documents that's the difference between a laptop-sized index and a cluster.

---

## Why *recursive* splitting

`RecursiveCharacterTextSplitter` walks a priority list of separators — section heading → paragraph → line → sentence → word — and only descends when a piece is still too big. It cuts at the largest natural boundary that fits, instead of slicing at exactly character 1000.

You can see the difference in the lab's section 2:

```
--- chunk_size=1000 -> 2 chunks ---
  [0] section='IT Support Runbook'
      # IT Support Runbook  ## VPN Troubleshooting  ### ERR_5521 - Certificate expired...

--- chunk_size=200 -> 10 chunks ---
  [4] section='ERR_5521 - Certificate expired'
      open a ticket with IT Support if you are off-network. Renewal cannot be performed...
```

Chunk `[4]` starts mid-thought: *"open a ticket with IT Support if you are off-network."* Open a ticket about what? The subject of that sentence is in the previous chunk. It's a grammatically valid fragment and a semantically orphaned one — and it will be embedded, indexed, retrieved and shown to an LLM as if it were a complete thought.

## Why overlap

An answer straddling a boundary gets split, and neither half ranks. Overlap slides the window so at least one chunk holds the complete statement. It costs storage (the `+15%` above), not quality. It's insurance, and it's cheap.

Note that overlap **reduces but does not eliminate** the severing problem — the 200-char row above still lost the answer despite 15% overlap. Overlap helps at the margin; it can't rescue a size that's fundamentally too small for your content.

---

## Chunking strategies, in order of cost

| Strategy | Idea | Cost | Use when |
|---|---|---|---|
| Fixed-size recursive | Cut at natural separators | ~0 | Default. Start here. |
| **+ contextual headers** | Prepend source/section to embedded text | ~0 | **Always.** Implemented here; +8% similarity, measured in [doc 01](01-embeddings.md) |
| Structure-aware | Split by markdown headers / HTML sections / code AST | low | Well-structured docs, code |
| Parent-document ("small-to-big") | Embed small chunks for precision, give the LLM the parent section | medium | **Directly solves the severing problem above.** Long technical docs, contracts |
| Semantic chunking | Split where sentence-to-sentence similarity drops | high (embed everything twice) | Unstructured prose with topic drift |
| Contextual retrieval | Cheap LLM writes "where this fits" per chunk | highest | When quality justifies an LLM call per chunk |

Parent-document deserves a second look given the lab result: you embed the 200-char chunk (sharp vector, ranks well) but hand the LLM the 1000-char parent (complete answer). It gets you the top of the score column *and* the YES column. That's usually the right upgrade when small chunks rank best but keep severing answers.

Also: **tables and code do not chunk like prose.** Splitting a table mid-row destroys it; every fragment needs the header row re-attached. Code should split on AST boundaries, not blank lines.

---

## What makes ingestion enterprise-grade

The through-line: each of these is cheap on day one and expensive to retrofit.

**1. Idempotent.** A stable `chunk_id` means re-running upserts instead of appending:

```python
ids = [c.metadata["chunk_id"] for c in chunks]
store.add_documents(batch, ids=ids[...])
```

Without ids, `add_documents` generates a UUID per chunk and appends — so a nightly job grows your corpus with *time* rather than content. And the failure compounds: ten copies of a chunk score identically and occupy your entire top-10 as a block, collapsing a `k=20` candidate pool into two distinct documents. Recall falls while the logs say "success". You can verify the guarantee: run `python main.py ingest` twice and watch `status` stay at 9 chunks.

**2. Metadata is first-class.** `source`, `section`, `ingested_at`, and in production `tenant_id` / `acl_groups` / `effective_date`. It drives filtered retrieval, citations, and permissions.

The RAG-specific wrinkle on permissions, worth stating plainly: **a retrieved chunk never has to be displayed for its contents to reach the user.** The LLM reads it and paraphrases it into the answer. In a normal app an authz bug shows the wrong record; here the leak arrives fluent, summarised, and stripped of the filename that would have made it obviously unauthorized. Filter in the store, never in Python afterwards.

**3. Observable.** Ingest failures are rarely exceptions — they're a PDF loader returning empty strings for scanned pages, or an API that started paginating. None of those raise. All of them log "complete".

```python
log.info("Ingest complete: %d docs -> %d chunks | collection=%s | config=%s", ...)
```

The counts *are* the detection mechanism. Alert on the delta: a >20% drop in chunk count between runs should page someone.

**4. Batched and resumable.** Embedding 200k chunks in one call times out at 90% and stores nothing. Batching bounds the blast radius to one batch. Note how this composes with idempotency: because ids are stable, **a crashed run is resumable by simply re-running it.** You don't need checkpoint logic — idempotency *is* the checkpoint.

**5. Incremental.** Hash each source, skip the unchanged. And the half everyone forgets: **deletion.** Remove a file from `data/corpus/`, re-run ingest, and nothing removes it from the index — the loop only writes what it currently finds. The retired policy sits there forever, answering questions with rules that no longer apply, competing with the new policy for the same queries.

Correct incremental ingest is a three-way reconciliation, not a loop:

| State | Action |
|---|---|
| In corpus, not in index | insert |
| In both, hash changed | re-embed, upsert |
| In both, hash same | skip ← the savings |
| **In index, not in corpus** | **delete** ← the forgotten one |

[`ingest.py`](../rag/ingest.py) does a full re-embed every run and never deletes. That's the largest gap between this teaching implementation and production — flagged in [doc 06](06-production-checklist.md).

---

## Try it

```bash
.venv\Scripts\python.exe examples\chunking_lab.py
```

Then, for the end-to-end version of the same lesson:

```bash
python main.py eval data/golden.json
```

Set `RAG_CHUNK_SIZE=200` in `.env`, re-ingest, re-run eval, and watch recall move across 22 questions instead of one. That loop — change one parameter, re-measure, keep or revert — is the core working rhythm of AI engineering, and it's the closest analogue you have to running a test suite.

---
Next: [03 — Retrieval](03-retrieval.md)
