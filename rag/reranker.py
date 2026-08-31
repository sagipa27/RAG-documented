"""
Reranking: the highest-leverage component in most RAG systems.

WHY THE VECTOR SEARCH RANKING IS NOT GOOD ENOUGH
------------------------------------------------
A bi-encoder (what embeddings are) encodes the query and the document
*separately*, then compares two vectors. The document was embedded long before
your question existed, so its vector cannot emphasise the part you asked about.
It compresses a whole passage into one point and calls it a day. That is what
makes it fast - you can precompute millions of vectors - and also what makes it
imprecise.

A cross-encoder reads the query and the document *together*, in one forward
pass, with full attention across both. It can notice that the passage mentions
your exact entity in a negated clause, or that it answers a superficially
similar but different question. It outputs a single relevance score.

    Bi-encoder:    cheap, precomputable, approximate ordering    -> use for recall
    Cross-encoder: no precomputation possible, far more accurate -> use for precision

The cost is that it must run once per (query, document) pair at query time. You
cannot run it over a million documents - which is precisely why it goes second,
over the ~20 candidates retrieval already narrowed down to.

TYPICAL IMPACT
--------------
Adding a reranker over an existing vector search is usually a larger quality
jump than switching to a better embedding model, and it is a two-line change.
If you do only one thing after basic RAG works, do this.

THE SECOND JOB: KNOWING WHEN TO SAY "I DON'T KNOW"
--------------------------------------------------
Vector search always returns k results - even for a question your corpus cannot
answer. Cosine similarity has no meaningful absolute threshold, so you cannot
tell "good match" from "least bad match". A reranker score *is* calibrated
enough to threshold: drop everything below `relevance_floor`, and if nothing
survives, the chain answers "I don't have that information" instead of
hallucinating from irrelevant context. That single guardrail removes a large
share of RAG hallucinations.

LATENCY BUDGET
--------------
Local cross-encoder over 20 candidates: ~50-200ms on CPU. Hosted rerank API:
one network round trip. Both are small next to generation. If it does hurt,
lower retrieval_k before you drop the reranker.
"""

from __future__ import annotations

import logging

from langchain_core.documents import Document

from .config import Settings, settings as default_settings

log = logging.getLogger(__name__)


class Reranker:
    """
    Thin backend-agnostic wrapper.

    Returns documents sorted by relevance, truncated to final_k, each carrying a
    `rerank_score` in metadata - keep that score: it is what you log, threshold
    and debug with.
    """

    def __init__(self, settings: Settings = default_settings) -> None:
        self.settings = settings
        self._backend = settings.reranker_backend
        self._model = None  #* lazily loaded: don't pay for it if unused

    def _local_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            log.info("Loading cross-encoder %s", self.settings.local_reranker_model)
            self._model = CrossEncoder(self.settings.local_reranker_model)
        return self._model

    def rerank(self, query: str, docs: list[Document]) -> list[Document]:
        if not docs or self._backend == "none":
            return docs[: self.settings.final_k]

        if self._backend == "voyage":
            scored = self._rerank_voyage(query, docs)
        else:
            scored = self._rerank_local(query, docs)

        #* Highest score first, then apply the "I don't know" guardrail.
        #! The floor is calibrated per reranker model - ms-marco emits logits
        #! (~-11..+11), Voyage returns 0-1. Swapping backends means re-tuning.
        scored.sort(key=lambda pair: pair[1], reverse=True)
        kept = [
            _with_score(doc, score)
            for doc, score in scored
            if score >= self.settings.relevance_floor
        ]

        log.info(
            "Reranked %d -> %d (top score %.3f, floor %.3f)",
            len(docs),
            len(kept),
            scored[0][1] if scored else float("nan"),
            self.settings.relevance_floor,
        )
        return kept[: self.settings.final_k]

    # ------------------------------------------------------------- backends
    def _rerank_local(self, query: str, docs: list[Document]) -> list[tuple[Document, float]]:
        model = self._local_model()
        #* One forward pass per (query, document) pair - this is the whole point.
        #* It is also why this can only ever see ~20 candidates, not 1M.
        pairs = [(query, d.page_content) for d in docs]
        scores = model.predict(pairs)
        return list(zip(docs, (float(s) for s in scores)))

    def _rerank_voyage(self, query: str, docs: list[Document]) -> list[tuple[Document, float]]:
        import voyageai

        client = voyageai.Client()
        result = client.rerank(
            query=query,
            documents=[d.page_content for d in docs],
            model=self.settings.voyage_reranker_model,
            top_k=len(docs),
        )
        return [(docs[r.index], float(r.relevance_score)) for r in result.results]


def _with_score(doc: Document, score: float) -> Document:
    doc.metadata["rerank_score"] = round(score, 4)
    return doc
