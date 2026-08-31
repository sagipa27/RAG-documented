"""
Embedding strategy.

WHAT AN EMBEDDING IS
--------------------
A function text -> vector (a list of ~384-2048 floats) with one property that
matters: texts with similar *meaning* land close together, measured by cosine
similarity. That is the whole trick behind semantic search. "How do I reset my
password?" and "I forgot my login credentials" share almost no keywords but sit
right next to each other in embedding space.

THE FOUR DECISIONS YOU ACTUALLY MAKE
------------------------------------
1. WHICH MODEL.
   - Local (all-MiniLM-L6-v2, 384 dims): free, CPU-friendly, no data leaves the
     machine, fine for English prose. Good default for learning and for
     regulated environments.
   - Hosted OpenAI (text-embedding-3-small, 1536 dims): cheap, strong general
     retrieval, one dependency you probably already have. -3-large (3072 dims)
     is better at ~6x the cost.
   - Hosted Voyage (voyage-3.5, 1024 dims): materially better recall on
     retrieval benchmarks, multilingual, long context.
   Both hosted options cost per token and ship your corpus to a vendor.
   - Domain-specific (voyage-code-3, voyage-law-2, ...): if your corpus is code
     or contracts, a domain model beats a bigger general model.
   Rule of thumb: shortlist from the MTEB retrieval leaderboard, then *verify on
   your own eval set* (docs/05). Leaderboard rank rarely survives contact with a
   real corpus.

2. SYMMETRIC vs ASYMMETRIC.
   Retrieval is asymmetric: a short question must match a long passage. Good
   retrieval models are trained for that and some expect *different prefixes*
   for queries and documents (E5 wants "query: " / "passage: "). Getting this
   wrong quietly costs 5-15% recall. LangChain models it with two methods,
   embed_query and embed_documents - always use the right one. That is why this
   module never exposes a single generic embed().

3. NORMALISATION + DISTANCE METRIC.
   Normalise vectors to unit length and cosine similarity becomes a dot product:
   faster, and the index metric then matches how the model was trained.
   Mismatching them (L2 over unnormalised vectors) is another silent quality
   killer.

4. WHAT TEXT YOU EMBED.
   You rarely embed the raw chunk. Prepending document title and section
   heading to each chunk is the cheapest retrieval win available - see
   chunking._contextualise, where we do exactly that.

COST / SCALE NOTE
-----------------
Embedding is a batch, cache-friendly workload. Embed once at ingest, store the
vectors, never re-embed at query time (except the query itself - one call).
Change the model and you MUST re-index everything; config.collection_name
enforces that for you.
"""

from __future__ import annotations

import logging

from langchain_core.embeddings import Embeddings

from .config import Settings, settings as default_settings

log = logging.getLogger(__name__)


def build_embeddings(settings: Settings = default_settings) -> Embeddings:
    """
    Factory returning a LangChain `Embeddings` object.

    Returning the *interface* rather than a concrete class is what keeps the
    rest of the pipeline backend-agnostic: the vector store, retriever and
    evaluator never know whether vectors came from your laptop or an API.
    """
    if settings.embedding_backend == "openai":
        from langchain_openai import OpenAIEmbeddings

        log.info("Embeddings: OpenAI %s", settings.openai_embedding_model)
        return OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            chunk_size=settings.embedding_batch_size,
            # OpenAI returns 5normalized vectors already, so cosine is the right
            # metric here too - which is what vectorstore.py configures.
            #
            # Optional: dimensions=256 truncates the vector (Matryoshka). A 6x
            # smaller index for a few points of recall - measure before using.
        )

    if settings.embedding_backend == "voyage":
        from langchain_voyageai import VoyageAIEmbeddings

        log.info("Embeddings: VoyageAI %s", settings.voyage_embedding_model)
        return VoyageAIEmbeddings(
            model=settings.voyage_embedding_model,
            batch_size=settings.embedding_batch_size,
            #* Guards against one oversized chunk failing an entire batch.
            truncation=True,
        )

    #* Local, offline. First call downloads ~90MB of weights and caches them.
    from langchain_huggingface import HuggingFaceEmbeddings

    log.info("Embeddings: local %s", settings.local_embedding_model)
    return HuggingFaceEmbeddings(
        model_name=settings.local_embedding_model,
        #! normalize_embeddings=True -> cosine == dot product, and it matches
        #! how this model family was trained. Dropping it degrades results
        #! silently: no error, just worse ranking.
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": settings.embedding_batch_size,
        },
    )
