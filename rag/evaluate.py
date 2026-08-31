"""
Evaluation: the part that separates a demo from a system.

THE RULE
--------
You cannot tune RAG by vibes. Chunk size, k, hybrid weights, reranker choice -
each is a hypothesis, and every one of them can help on one corpus and hurt on
another. Build a small golden set (30-50 real questions with known answer
locations) before tuning anything. It is a couple of hours of work and it is the
difference between improving the system and randomly perturbing it.

EVALUATE THE TWO HALVES SEPARATELY
----------------------------------
When an answer is wrong, exactly one of two things happened:
  a) the right chunk was never retrieved   -> a retrieval problem
  b) it was retrieved and the model fumbled -> a generation problem
They have completely different fixes, so measure them apart.

RETRIEVAL METRICS (computed here, no LLM needed - cheap, deterministic)
-----------------------------------------------------------------------
- Recall@k     : did the correct chunk appear in the top k at all? The metric
                 for stage 1. If recall@20 is low, no reranker or prompt can
                 save you - fix chunking, embeddings or hybrid search.
- Precision@k  : how much of what we sent was actually relevant. Wasted context.
- MRR          : 1/rank of the first correct document. Rewards putting the right
                 answer first - the metric for stage 2 (reranking).
- Hit rate     : fraction of questions with at least one correct document.

GENERATION METRICS (need an LLM judge - see the note at the bottom)
-------------------------------------------------------------------
- Faithfulness    : is every claim supported by the retrieved context?
                    This is the hallucination metric. Watch it above all others.
- Answer relevance: does it actually address the question?
- Context relevance: was the retrieved context on-topic?
The RAGAS library implements these; the loop below deliberately stays
dependency-free so you can see what is being measured.

HOW TO USE THIS IN PRACTICE
---------------------------
Change one setting -> re-run -> compare against the previous fingerprint. Keep a
CSV of (fingerprint, recall@k, MRR, latency, cost). That log is your evidence
when someone asks why chunk_size is 1000.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import Settings, settings as default_settings
from .retriever import build_retriever
from .reranker import Reranker

log = logging.getLogger(__name__)


@dataclass
class EvalCase:
    """One golden question plus the sources that should answer it."""

    question: str
    relevant_sources: list[str]  # matched against metadata['source_name']


@dataclass
class EvalReport:
    config_fingerprint: str
    n_cases: int
    hit_rate: float
    recall_at_k: float
    precision_at_k: float
    mrr: float

    def pretty(self) -> str:
        return (
            f"config={self.config_fingerprint}  n={self.n_cases}\n"
            f"  hit rate     {self.hit_rate:.2%}\n"
            f"  recall@k     {self.recall_at_k:.2%}\n"
            f"  precision@k  {self.precision_at_k:.2%}\n"
            f"  MRR          {self.mrr:.3f}"
        )


def load_cases(path: Path) -> list[EvalCase]:
    """Golden set as JSON: [{"question": ..., "relevant_sources": [...]}, ...]"""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalCase(**item) for item in raw]


def evaluate_retrieval(
    cases: list[EvalCase],
    settings: Settings = default_settings,
    with_reranker: bool = True,
) -> EvalReport:
    """
    Run the retrieval half of the pipeline over the golden set.

    Toggle `with_reranker` and re-run to see exactly what reranking buys you -
    recall@k stays flat (the reranker cannot retrieve what stage 1 missed) while
    MRR and precision should climb. Seeing those two numbers move in that
    pattern is the clearest demonstration of what a reranker does.
    """
    retriever = build_retriever(settings)
    reranker = Reranker(settings) if with_reranker else None

    hits = recalls = precisions = reciprocal_ranks = 0.0

    for case in cases:
        docs = retriever.invoke(case.question)
        if reranker:
            docs = reranker.rerank(case.question, docs)
        else:
            docs = docs[: settings.final_k]

        retrieved = [d.metadata.get("source_name") for d in docs]
        relevant = set(case.relevant_sources)
        found = [s for s in retrieved if s in relevant]

        hits += 1.0 if found else 0.0
        recalls += len(set(found)) / len(relevant) if relevant else 0.0
        precisions += len(found) / len(retrieved) if retrieved else 0.0

        #* MRR: reward the rank at which the first relevant document appears.
        for rank, source in enumerate(retrieved, start=1):
            if source in relevant:
                reciprocal_ranks += 1 / rank
                break

    n = max(len(cases), 1)
    report = EvalReport(
        config_fingerprint=settings.fingerprint(),
        n_cases=len(cases),
        hit_rate=hits / n,
        recall_at_k=recalls / n,
        precision_at_k=precisions / n,
        mrr=reciprocal_ranks / n,
    )
    log.info("Eval: %s", asdict(report))
    return report


# ---------------------------------------------------------------------------
# LLM-as-judge faithfulness (sketch)
# ---------------------------------------------------------------------------
FAITHFULNESS_PROMPT = """You are grading a RAG answer for FAITHFULNESS only.

Context given to the assistant:
{context}

Assistant answer:
{answer}

Split the answer into atomic claims. For each, decide whether the context
supports it. Reply as JSON: {{"supported": int, "total": int, "unsupported": [str]}}
Judge support only - not whether the claim is true in the world."""
# Use a strong model as the judge (claude-opus-5) and never the same prompt that
# generated the answer: a model grading its own reasoning is a weak check. Spot
# check the judge against human labels before you trust its numbers.
