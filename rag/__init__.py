"""
Enterprise-grade RAG reference implementation, built for learning.

Read the modules in pipeline order - each one is a lesson:

    config.py      why every knob lives in one reproducible place
    ingest.py      the offline loop: load -> chunk -> embed -> index
    chunking.py    chunk size, overlap, and contextual headers
    embeddings.py  embedding strategy and model choice
    vectorstore.py ANN search, distance metrics, metadata filtering / ACLs
    retriever.py   two-stage retrieval, hybrid dense+BM25, MMR, query rewriting
    reranker.py    cross-encoders, and how to earn the right to say "I don't know"
    chain.py       grounded generation with citations
    evaluate.py    measuring retrieval and generation separately

Prose walkthroughs live in ../docs/.
"""

from .config import Settings, settings

__all__ = ["Settings", "settings"]
