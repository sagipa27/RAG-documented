# 02 — Chunking & Ingestion

> Code: [`rag/chunking.py`](../rag/chunking.py), [`rag/ingest.py`](../rag/ingest.py)

## Two loops, different clocks

```
INGEST  (offline, batch, minutes–hours)   load → clean → chunk → embed → upsert
QUERY   (online, per user, milliseconds)  embed query → retrieve → rerank → generate
```

Design rule: **anything that does not depend on the query belongs in the ingest loop.** Most latency and cost problems in RAG are things that drifted into the query loop.

## Why chunk

1. **Precision.** One embedding = one point in space. Embed 50 pages and you get the average meaning of 50 pages, which matches nothing specific.
2. **Context budget.** Retrieved text is pasted into every prompt and paid for every time.

## The trade-off, concretely

| Chunk size | Failure mode |
|---|---|
| 200 chars | "…must be renewed annually." — renewed by *whom*? Answer fragment, no context. |
| 1000 chars | Usually right for prose. |
| 4000 chars | Vector diluted across many topics; ranks poorly; wastes tokens when it does rank. |

Start at **800–1200 characters with 10–20% overlap** for prose. Then *measure* (doc 05). Chunk size is an empirical parameter, and its best value depends on your documents, not on best practice.

## Why recursive splitting

`RecursiveCharacterTextSplitter` tries separators in priority order — section heading → paragraph → line → sentence → word — and only descends when a piece is still too big. So it cuts at the largest natural boundary that fits, rather than slicing mid-sentence at exactly character 1000.

Our separator list (see `chunking.SEPARATORS`) puts markdown headings first, so sections stay whole when they can.

## Why overlap

An answer that straddles a boundary gets split in half, and neither half ranks. Overlap slides the window so at least one chunk contains the complete statement. It costs storage, not quality.

## Chunking strategies, in order of cost

| Strategy | Idea | Cost | Use when |
|---|---|---|---|
| Fixed-size recursive | Cut at natural separators | ~0 | Default. Start here. |
| **+ contextual headers** | Prepend source/section to the embedded text | ~0 | **Always.** Implemented here. |
| Structure-aware | Split by markdown headers / HTML sections / code AST | low | Well-structured docs, code |
| Parent-document ("small-to-big") | Embed small chunks, give the LLM the parent section | medium | Long technical docs, contracts |
| Semantic chunking | Split where sentence-to-sentence similarity drops | high (embed everything twice) | Unstructured prose with topic drift |
| Contextual retrieval (LLM preamble per chunk) | Cheap model writes "where this fits" per chunk | highest | When quality justifies an LLM call per chunk |

Also: **tables and code do not chunk like prose.** Splitting a table mid-row destroys it. Extract tables separately and keep the header row with every fragment.

## What makes ingestion enterprise-grade

1. **Idempotent.** Stable `chunk_id` → re-running upserts instead of appending. Without it your index fills with duplicates that crowd out real answers.
2. **Metadata is first-class.** `source`, `section`, `ingested_at`, and in production `tenant_id` / `acl_groups` / `effective_date`. Metadata drives filtered retrieval, permissions and citations. **Retrieval without ACL filtering is a data-leak incident waiting to happen** — and note that the LLM will happily summarise a document the user was never allowed to see.
3. **Observable.** Log documents in, chunks out, files skipped. A loader change that quietly drops 90% of your corpus is only visible if you count.
4. **Batched and resumable.** A failure should cost one batch, not the run.
5. **Incremental.** Real systems re-ingest only what changed (content hash per source) and hard-delete removed documents — stale chunks answering with retired policy is a common and embarrassing failure.

## Try it

```bash
python main.py ingest
```

Then change `RAG_CHUNK_SIZE` to 300 in `.env`, re-ingest, and run `python main.py inspect "how do I request vacation"` to see the retrieved fragments become uselessly small.

---
Next: [03 — Retrieval](03-retrieval.md)
