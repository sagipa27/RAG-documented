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

COMMENT LEGEND (Better Comments plugin)
---------------------------------------
Inline comments are tagged so the colour tells you how to read the line:

    #*  THE INSIGHT      why this design, not just what the code does.
                         Read these first; they are the teaching payload.
    #!  THE TRAP         a silent failure. Nothing raises, results just get
                         worse. These are the lines that cost people weeks.
    #?  OPEN QUESTION    a decision point, or code you would add in production.
    # TODO:              a known, deliberate gap in this implementation.

Untagged comments are ordinary "what this line does" notes.

The #! tag is the important one. Almost every hard bug in a RAG system is
"wrong but not broken" - a mismatched distance metric, a tokenisation
mismatch, a filter applied too late. None of them throw.
"""

from .config import Settings, settings

__all__ = ["Settings", "settings"]
