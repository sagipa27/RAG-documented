"""
Central configuration.

WHY A CONFIG OBJECT AT ALL?
---------------------------
The single biggest difference between a notebook RAG demo and an enterprise RAG
system is that every knob (chunk size, k, model name, index name) is *declared*
in one place instead of being scattered as magic numbers across the code.

That matters because RAG quality work is empirical: you will run the same
pipeline 50 times with different chunk sizes and different k values, and you
need to know exactly which configuration produced which score. A frozen,
serialisable settings object gives you that: log `settings.fingerprint()` next
to every evaluation run and the experiment becomes reproducible.

It also protects you from a subtle, very common production bug: querying an
index that was built with a *different* embedding model. Vectors from model A
and model B live in different spaces; the search silently returns garbage
instead of raising. We defend against this in `vectorstore.py` by stamping the
collection name with the embedding model id (see `collection_name`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """All tunable behaviour, loaded from environment / .env with `RAG_` prefix."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_prefix="RAG_",
        extra="ignore",
    )

    #* ---------------------------------------------------------------- paths
    corpus_dir: Path = PROJECT_ROOT / "data" / "corpus"
    index_dir: Path = PROJECT_ROOT / "data" / "index"

    #* ----------------------------------------------------------- generation
    # The generation model is a swappable dependency, like the embedding model.
    # Keeping the provider behind a setting means you can re-run the same eval
    # set against two vendors and compare - which is the only honest way to
    # choose one.
    #
    #   openai    : gpt-4.1 (workhorse), gpt-4.1-mini (cheap rewriting/routing)
    #   anthropic : claude-sonnet-5 (workhorse), claude-opus-5 (hard reasoning),
    #               claude-haiku-4-5-20251001 (cheap rewriting/routing)
    llm_provider: Literal["openai", "anthropic"] = "openai"
    llm_model: str = "gpt-4.1"
    llm_temperature: float = 0.0  #* reproducible, not creative
    llm_max_tokens: int = 1024

    #* ----------------------------------------------------------- embeddings
    # See docs/01-embeddings.md for how to choose between these.
    embedding_backend: Literal["local", "openai", "voyage"] = "local"
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # text-embedding-3-small: 1536 dims, cheap, strong. -3-large is 3072 dims
    # and better, at ~6x the price. Both support Matryoshka truncation via
    # `dimensions=` if index size becomes the constraint (see docs/01).
    openai_embedding_model: str = "text-embedding-3-small"
    voyage_embedding_model: str = "voyage-3.5"
    embedding_batch_size: int = 64

    #* ------------------------------------------------------------- chunking
    chunk_size: int = 1000       #* characters, not tokens (see docs/02)
    chunk_overlap: int = 150     # ~15% overlap: insurance against a bad cut
    min_chunk_chars: int = 80    # drop nav/boilerplate fragments

    #* ------------------------------------------------------------ retrieval
    #* The two-stage principle, as two numbers. See docs/03.
    retrieval_k: int = 20        #* wide net: RECALL stage
    final_k: int = 5             #* narrow: PRECISION stage, what the LLM sees
    hybrid: bool = True          # dense + BM25 (see docs/03)
    dense_weight: float = 0.6    # weight of the dense leg in hybrid fusion
    mmr_lambda: float = 0.5      # 1.0 = pure relevance, 0.0 = pure diversity
    use_mmr: bool = False        #! MMR *or* reranker; they fight (docs/03 §5)

    #* ------------------------------------------------------------ reranking
    reranker_backend: Literal["local", "voyage", "none"] = "local"
    local_reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    voyage_reranker_model: str = "rerank-2.5"
    # Documents scoring below this after reranking are dropped entirely.
    # This is the guardrail that lets the system answer "I don't know".
    #
    #! The scale is MODEL-SPECIFIC. The local ms-marco cross-encoder emits
    # unbounded logits (roughly -11..+11), NOT a 0-1 probability, so 0.0 means
    # "~50% confident" and is far too aggressive - it discards correct answers.
    # -8.0 was calibrated on data/golden.json (see docs/04): it keeps 95% hit
    # rate at 79% precision. Voyage rerank returns 0-1 instead, so switching
    # backends means re-calibrating this. Always tune it on your own eval set.
    relevance_floor: float = -8.0

    #* ------------------------------------------------------------------ misc
    request_timeout_s: int = 60
    max_retries: int = 3
    log_level: str = "INFO"

    #* ----------------------------------------------------------- derived ids
    @property
    def embedding_model_id(self) -> str:
        """The model actually used, whichever backend is active."""
        return {
            "voyage": self.voyage_embedding_model,
            "openai": self.openai_embedding_model,
            "local": self.local_embedding_model,
        }[self.embedding_backend]

    @property
    def collection_name(self) -> str:
        """
        Collection name is derived from the embedding model.

        Change the embedding model -> you get a *different* collection, so you
        can never accidentally query model-A vectors with a model-B query
        vector. This one line prevents a whole class of silent-quality bugs.
        """
        slug = self.embedding_model_id.replace("/", "_").replace(".", "-")
        return f"rag__{slug}"

    def fingerprint(self) -> str:
        """Short stable hash of the retrieval-relevant settings, for experiment logs."""
        relevant = {
            "embedding": self.embedding_model_id,
            "chunk": (self.chunk_size, self.chunk_overlap),
            "retrieval": (self.retrieval_k, self.final_k, self.hybrid, self.dense_weight),
            "rerank": (self.reranker_backend, self.relevance_floor),
        }
        blob = json.dumps(relevant, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:10]


settings = Settings()  # import this, don't re-instantiate
