"""
Chunking: turning documents into retrievable units.

WHY CHUNK AT ALL?
-----------------
Two independent reasons, and confusing them leads to bad chunk sizes:

1. RETRIEVAL PRECISION. An embedding is one fixed-size vector. Embed a 50-page
   PDF and you get the "average meaning" of 50 pages, which matches nothing in
   particular. Smaller units -> sharper vectors -> better ranking.
2. CONTEXT BUDGET. Whatever you retrieve is pasted into the prompt and paid for
   on every single query.

THE TENSION
-----------
Too small: the chunk no longer contains the answer, only a fragment of it
("...must be renewed annually." - renewed by whom?).
Too large: the vector is diluted and you burn tokens on irrelevant text.

Practical starting point for prose: 800-1200 characters, 10-20% overlap. Then
tune it against an eval set - this is a measurable parameter, not a taste.

WHY *RECURSIVE* CHARACTER SPLITTING?
------------------------------------
RecursiveCharacterTextSplitter walks a priority list of separators - section,
paragraph, line, sentence, word - and only descends when a piece is still too
big. Effect: it cuts at the most semantically natural boundary that fits,
instead of slicing mid-word at exactly 1000 characters.

WHY OVERLAP?
------------
An answer straddling a boundary would otherwise be split in half and neither
half would rank. Overlap slides a window so at least one chunk holds the whole
statement. It costs storage, not quality.

THE BIG WIN: CONTEXTUAL HEADERS
-------------------------------
A chunk from the middle of a document has lost all context: which document,
which section. We prepend that metadata into the embedded text itself
(_contextualise). Two lines of code that routinely beat a fancier retriever,
because they make every chunk self-describing.

STRATEGIES TO KNOW BY NAME (not implemented here)
-------------------------------------------------
- Semantic chunking: split where embedding similarity between consecutive
  sentences drops. Better boundaries, ~10x ingest cost.
- Parent-document / small-to-big: embed small chunks for precision, but hand
  the LLM the larger parent section. Excellent for long technical docs.
- Contextual retrieval (Anthropic): have a cheap model write a one-sentence
  "where this fits in the document" preamble per chunk. Biggest reported gains,
  highest ingest cost. _contextualise is the free approximation of it.
"""

from __future__ import annotations

import logging

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Settings, settings as default_settings

log = logging.getLogger(__name__)

#* Ordered by "how big a semantic break is this". The splitter walks this list
#* top-down and stops at the first separator that produces small-enough pieces.
#* This is why overlap rarely fires on clean markdown - see docs/02.
SEPARATORS = [
    "\n## ",   # markdown H2 - a whole section
    "\n### ",  # markdown H3
    "\n\n",    # paragraph
    "\n",      # line
    ". ",      # sentence
    " ",       # word
    "",        # character (last resort)
]


def build_splitter(settings: Settings = default_settings) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=SEPARATORS,
        # Measured in characters for determinism. To respect a hard token
        # budget instead, pass length_function=<your tokenizer's len>.
        length_function=len,
        keep_separator=True,
    )


def _infer_section(text: str) -> str | None:
    """Cheap heuristic: the first markdown heading inside the chunk names it."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip()
    return None


def _contextualise(chunk: Document) -> Document:
    """
    Prepend source/section context to the text that will be embedded.

    Before: "Renewal requires manager approval."
    After:  "[Source: hr-policy.md | Section: Contractor Renewals]
             Renewal requires manager approval."

    The retriever now matches "contractor renewal approval" even though the
    chunk itself never used the word "contractor".
    """
    source = chunk.metadata.get("source_name", "unknown")
    section = chunk.metadata.get("section")
    header = f"[Source: {source}"
    if section:
        header += f" | Section: {section}"
    header += "]"
    chunk.page_content = f"{header}\n{chunk.page_content}"
    return chunk


def chunk_documents(
    docs: list[Document],
    settings: Settings = default_settings,
) -> list[Document]:
    """Split, enrich metadata, drop boilerplate, then contextualise."""
    splitter = build_splitter(settings)
    out: list[Document] = []

    for doc in docs:
        pieces = splitter.split_documents([doc])
        current_section: str | None = None

        for i, piece in enumerate(pieces):
            #* Carry the last seen heading forward, so chunks *after* a heading
            #* still know which section they belong to.
            current_section = _infer_section(piece.page_content) or current_section

            #* Filter navigation cruft and stray footers. Cheap, high value:
            #* junk chunks pollute the top-k and crowd out real answers.
            if len(piece.page_content.strip()) < settings.min_chunk_chars:
                continue

            piece.metadata.update(
                {
                    "chunk_index": i,
                    "section": current_section,
                    #* A stable id makes re-ingestion idempotent (see ingest.py).
                    "chunk_id": f"{piece.metadata.get('source_name', 'doc')}::{i}",
                }
            )
            out.append(_contextualise(piece))

    log.info("Chunked %d documents into %d chunks", len(docs), len(out))
    return out
