"""
Vector store: where the vectors live and how they are searched.

WHAT IT ACTUALLY DOES
---------------------
Stores (id, vector, text, metadata) and answers one question fast:
"give me the N stored vectors closest to this query vector".

Exact nearest-neighbour search is O(N) per query. Beyond ~100k vectors that is
too slow, so real stores use ANN indexes (HNSW, IVF-PQ). ANN is *approximate* -
you trade a few percent of recall for orders of magnitude of speed. HNSW's
knobs: `ef_construction` (index build quality), `M` (graph connectivity),
`ef_search` (query-time effort; raise it to buy recall back with latency).

CHOOSING ONE (the honest version)
---------------------------------
- Chroma (used here): zero-ops, file-backed, perfect for learning and for
  corpora under a few hundred thousand chunks.
- pgvector: the boring enterprise answer. Your documents, ACLs and vectors live
  in one transactional database, so filtered search and permissions are just
  SQL. Choose this unless you have a reason not to.
- Managed (Pinecone, Vertex, Azure AI Search): pick when you need horizontal
  scale, multi-region, or hybrid search you do not want to operate yourself.

The application code below only depends on the LangChain `VectorStore`
interface, so swapping backends is a change in this file alone.

THE FILTER IS NOT OPTIONAL
--------------------------
`similarity_search(query, filter={"tenant_id": ...})` is how multi-tenancy and
document-level permissions are enforced. Apply the filter in the *store*, never
in Python after retrieval: post-filtering silently shrinks your k, and any code
path that forgets it leaks data.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.vectorstores import VectorStore

from .config import Settings, settings as default_settings
from .embeddings import build_embeddings

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _cached_store(collection: str, index_dir: str, backend: str, model: str) -> VectorStore:
    """Cached by the values that define the index, so we build the client once."""
    #* Cache key includes the embedding model: a different model can never
    #* reuse another model's client, and therefore never its collection.
    embeddings = build_embeddings(default_settings)
    return Chroma(
        collection_name=collection,
        embedding_function=embeddings,
        persist_directory=index_dir,
        #! Cosine matches our normalised embeddings. Chroma defaults to L2;
        #! leaving that default with normalised vectors is a classic silent
        #! quality bug - nothing raises, results just get worse.
        collection_metadata={"hnsw:space": "cosine"},
    )


def get_vectorstore(settings: Settings = default_settings) -> VectorStore:
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    store = _cached_store(
        settings.collection_name,
        str(settings.index_dir),
        settings.embedding_backend,
        settings.embedding_model_id,
    )
    log.debug("Vector store ready: %s", settings.collection_name)
    return store


def count(settings: Settings = default_settings) -> int:
    """How many chunks are indexed. Useful as a health check before querying."""
    store = get_vectorstore(settings)
    return store._collection.count()  # noqa: SLF001 - Chroma exposes no public count
