"""
Retrieval: finding candidate chunks.

THE CENTRAL IDEA: TWO STAGES, TWO DIFFERENT GOALS
-------------------------------------------------
    Stage 1  RECALL     cheap, wide   -> retrieval_k (e.g. 20) candidates
    Stage 2  PRECISION  costly, narrow-> final_k (e.g. 5) documents  [reranker.py]

Stage 1 must not lose the right answer; a bit of noise is acceptable because
stage 2 will clean it up. Stage 2 must order what survives correctly. Trying to
do both in one step is the most common design mistake in RAG: people set k=3 on
a plain vector search and then blame the LLM for the missing answer.

WHY HYBRID (DENSE + SPARSE)?
----------------------------
- DENSE (embeddings) understands meaning but is fuzzy about exact strings. It
  will happily rank "ERR_5521" near "ERR_5522".
- SPARSE (BM25, keyword statistics) is exact and =unbeatable on identifiers,
  error codes, product SKUs, surnames, acronyms - and needs no model at all.
  BM25 scores a document by term frequency, damped, weighted by how rare the
  term is across the corpus (IDF), normalised by document length.

Their failure modes are complementary, which is exactly when ensembling pays.
Hybrid retrieval is typically the second-biggest quality win in a RAG system,
after reranking.

HOW THE TWO LISTS ARE MERGED
----------------------------
Their scores are not comparable (cosine in [-1,1] vs unbounded BM25), so you
never add raw scores. LangChain's EnsembleRetriever uses Reciprocal Rank Fusion:

    RRF(d) = sum over retrievers of  weight / (k_const + rank(d))

Only *ranks* matter, which makes it robust and scale-free. A document ranked
highly by both legs wins; one ranked highly by a single leg still gets through.

MMR (Maximal Marginal Relevance)
--------------------------------
An optional diversity re-ranking: iteratively pick the document that maximises
    lambda * relevance(q, d) - (1 - lambda) * max similarity(d, already_picked)
It fixes the "top 5 results are five near-copies of the same paragraph" problem,
which wastes context window. Use MMR *or* a cross-encoder reranker; combining
them tends to fight itself. MMR helps most with redundant corpora.

QUERY TRANSFORMATION (the layer above this one)
-----------------------------------------------
Real user queries are bad search queries. Common fixes, all cheap with a small
model like Haiku:
- Rewriting: resolve pronouns and chat history into a standalone question.
  Skipping this is why multi-turn RAG chatbots feel broken.
- Multi-query: generate 3 paraphrases, retrieve for each, fuse. Buys recall.
- HyDE: have the LLM hallucinate an *answer*, embed that, and search with it -
  answers look more like passages than questions do.
- Decomposition: split a compound question into sub-questions, retrieve each.
`build_multi_query_retriever` below shows the multi-query variant.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever

from .config import Settings, settings as default_settings
from .vectorstore import get_vectorstore

log = logging.getLogger(__name__)


def build_dense_retriever(
    settings: Settings = default_settings,
    metadata_filter: dict[str, Any] | None = None,
) -> BaseRetriever:
    """Vector similarity (or MMR) search over the index."""
    store = get_vectorstore(settings)

    search_kwargs: dict[str, Any] = {"k": settings.retrieval_k}
    if metadata_filter:
        #! Enforced INSIDE the store. Post-filtering in Python fails open and
        #! silently shrinks k - see the ACL note in vectorstore.py.
        search_kwargs["filter"] = metadata_filter

    if settings.use_mmr:
        search_kwargs.update(
            {
                #* fetch_k is the candidate pool MMR diversifies down to k.
                "fetch_k": settings.retrieval_k * 3,
                "lambda_mult": settings.mmr_lambda,
            }
        )
        return store.as_retriever(search_type="mmr", search_kwargs=search_kwargs)

    return store.as_retriever(search_type="similarity", search_kwargs=search_kwargs)


def build_sparse_retriever(
    documents: list[Document],
    settings: Settings = default_settings,
) -> BaseRetriever:
    """
    BM25 keyword retrieval.

    Note the constraint: this implementation is in-memory and needs the corpus
    text. That is fine up to ~100k chunks. Past that, use a store with native
    hybrid search (Elasticsearch, Vespa, pgvector + tsvector, Azure AI Search)
    so the lexical index lives next to the vectors instead of in your process.
    """
    retriever = BM25Retriever.from_documents(documents)
    retriever.k = settings.retrieval_k
    return retriever


def build_retriever(
    settings: Settings = default_settings,
    documents: list[Document] | None = None,
    metadata_filter: dict[str, Any] | None = None,
) -> BaseRetriever:
    """
    The stage-1 retriever the rest of the app uses.

    Hybrid when `documents` are available for the BM25 leg, dense-only otherwise.
    """
    dense = build_dense_retriever(settings, metadata_filter)

    if not settings.hybrid or not documents:
        log.info("Retriever: dense only (k=%d)", settings.retrieval_k)
        return dense

    sparse = build_sparse_retriever(documents, settings)
    log.info(
        "Retriever: hybrid dense=%.2f / bm25=%.2f (k=%d)",
        settings.dense_weight,
        1 - settings.dense_weight,
        settings.retrieval_k,
    )
    return EnsembleRetriever(
        retrievers=[dense, sparse],
        weights=[settings.dense_weight, 1 - settings.dense_weight],
    )


def build_multi_query_retriever(
    base: BaseRetriever,
    llm: BaseChatModel,
) -> BaseRetriever:
    """
    Optional recall booster: the LLM writes several paraphrases of the question,
    each is retrieved for, and the union is returned.

    Cost: one extra small-model call per query, plus N times the retrieval.
    Worth it when users ask short or ambiguous questions; wasteful when queries
    are already precise (e.g. error codes).
    """
    from langchain.retrievers.multi_query import MultiQueryRetriever

    return MultiQueryRetriever.from_llm(retriever=base, llm=llm)
