"""
Ingestion: corpus -> Documents -> chunks -> vectors -> index.

THE MENTAL MODEL
----------------
RAG has two loops that run at completely different frequencies:

  INGEST (offline, minutes-hours, batch)   load -> clean -> chunk -> embed -> upsert
  QUERY  (online, milliseconds, per user)  embed query -> retrieve -> rerank -> generate

Everything expensive belongs in the ingest loop. If you find yourself computing
something per-request that does not depend on the request, move it here.

WHAT MAKES INGESTION "ENTERPRISE GRADE"
---------------------------------------
1. IDEMPOTENT. Running it twice must not double your corpus. We derive a stable
   chunk_id and pass it as the vector-store id, so a re-run upserts instead of
   appending. Without this, duplicates dominate your top-k within a month.
2. METADATA IS FIRST-CLASS. source, section, ingested_at, and (in a real system)
   tenant_id / acl_groups / effective_date. Metadata is what powers filtered
   retrieval, permission enforcement and citation. Retrieval without ACL
   filtering is a data-leak incident waiting to happen.
3. OBSERVABLE. Count documents in, chunks out, characters skipped. A silent drop
   from 4,000 chunks to 40 after a loader upgrade is the kind of thing you only
   catch if you log it.
4. RESUMABLE / BATCHED. Embedding a large corpus in one call will time out. We
   upsert in batches so a failure costs one batch, not the run.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

from langchain_community.document_loaders import (
    BSHTMLLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document

from .chunking import chunk_documents
from .config import Settings, settings as default_settings
from .vectorstore import get_vectorstore

log = logging.getLogger(__name__)

# Which loader handles which extension. In production this table grows to cover
# Confluence, SharePoint, Jira, S3, Postgres... but the shape stays the same:
# every source produces `Document(page_content, metadata)` and the rest of the
# pipeline stays unchanged. That uniform document interface is the main reason
# to use LangChain here at all.
LOADERS = {
    ".md": TextLoader,
    ".txt": TextLoader,
    ".pdf": PyPDFLoader,
    ".html": BSHTMLLoader,
}


def load_corpus(settings: Settings = default_settings) -> list[Document]:
    """Walk the corpus directory and load every supported file."""
    docs: list[Document] = []
    corpus_dir = Path(settings.corpus_dir)

    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    for path in sorted(corpus_dir.rglob("*")):
        loader_cls = LOADERS.get(path.suffix.lower())
        if not path.is_file() or loader_cls is None:
            continue

        try:
            kwargs = {"encoding": "utf-8"} if loader_cls is TextLoader else {}
            loaded = loader_cls(str(path), **kwargs).load()
        except Exception:  #* one bad file must not kill the whole ingest
            log.exception("Failed to load %s - skipping", path)
            continue

        for doc in loaded:
            doc.metadata.update(
                {
                    "source": str(path),
                    "source_name": path.name,
                    "ingested_at": datetime.now(timezone.utc).isoformat(),
                    #! Attach access control HERE in a real deployment. The
                    #! retriever filters on it, so a user can never have the
                    #! LLM summarise a document they may not read. A chunk
                    #! never has to be displayed for its contents to leak.
                    #? "tenant_id": ..., "acl_groups": [...],
                }
            )
        docs.extend(loaded)
        log.info("Loaded %s (%d parts)", path.name, len(loaded))

    return docs


def ingest(settings: Settings = default_settings, batch_size: int = 128) -> int:
    """Full ingest run. Returns the number of chunks indexed."""
    docs = load_corpus(settings)
    if not docs:
        log.warning("No documents found in %s", settings.corpus_dir)
        return 0

    chunks = chunk_documents(docs, settings)
    store = get_vectorstore(settings)

    #* Stable ids => re-running ingest updates existing rows instead of
    #* duplicating them. This is the idempotency guarantee: run `ingest`
    #* twice and `status` still reports the same chunk count.
    # TODO: incremental ingest - skip unchanged sources by content hash, and
    # TODO: DELETE chunks whose source file is gone (see docs/02, docs/06).
    ids = [c.metadata["chunk_id"] for c in chunks]

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        store.add_documents(batch, ids=ids[start : start + batch_size])
        log.info("Indexed %d/%d chunks", min(start + batch_size, len(chunks)), len(chunks))

    log.info(
        "Ingest complete: %d docs -> %d chunks | collection=%s | config=%s",
        len(docs),
        len(chunks),
        settings.collection_name,
        settings.fingerprint(),
    )
    return len(chunks)
