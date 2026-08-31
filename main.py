"""
CLI entry point.

    python main.py ingest                 # build the index
    python main.py ask "your question"    # query it
    python main.py inspect "question"     # see retrieval vs reranking, no LLM
    python main.py eval data/golden.json  # score retrieval on a golden set
    python main.py status                 # index health

`inspect` is the one to reach for while learning: it prints the candidate list
before and after reranking, so you can watch the ordering change.
"""

from __future__ import annotations

import argparse
import logging
import sys

from dotenv import load_dotenv

load_dotenv()

from rag.config import settings  # noqa: E402
from rag.ingest import ingest, load_corpus  # noqa: E402
from rag.chunking import chunk_documents  # noqa: E402


def _setup_logging() -> None:
    logging.basicConfig(
        level=settings.log_level,
        format="%(levelname)-7s %(name)-18s %(message)s",
    )


def _bm25_corpus():
    """
    BM25 needs the chunk texts in memory. We rebuild them from the corpus at
    startup - fine for a teaching system. In production you would persist the
    chunks (or use a store with native hybrid search) rather than re-chunking.
    """
    if not settings.hybrid:
        return None
    return chunk_documents(load_corpus(settings), settings)


def cmd_ingest(_: argparse.Namespace) -> int:
    n = ingest(settings)
    print(f"Indexed {n} chunks into '{settings.collection_name}'.")
    return 0


def cmd_status(_: argparse.Namespace) -> int:
    from rag.vectorstore import count

    print(f"collection : {settings.collection_name}")
    print(f"embedding  : {settings.embedding_model_id} ({settings.embedding_backend})")
    print(f"reranker   : {settings.reranker_backend}")
    print(f"chunks     : {count(settings)}")
    print(f"config     : {settings.fingerprint()}")
    return 0


def _check_api_key() -> str | None:
    """
    Fail fast and legibly when the generation key is missing.

    Worth doing before the pipeline runs at all: without this, you pay for
    embedding + reranking, wait for the cross-encoder to load, and *then* get a
    40-line traceback ending in a 401. Cheap checks belong before expensive work.
    """
    import os

    #* Cheap checks belong before expensive work.
    var = "ANTHROPIC_API_KEY" if settings.llm_provider == "anthropic" else "OPENAI_API_KEY"
    key = os.environ.get(var, "")

    if not key:
        return f"{var} is not set."
    #! The .env.example template ships placeholders ending in "..." - a very
    #! common "it doesn't work" cause, and indistinguishable from a real key
    #! until the API rejects it 40 lines into a traceback.
    if key.endswith("...") or key in {"sk-proj-...", "sk-ant-..."}:
        return f"{var} is still the placeholder from .env.example ({key!r})."
    return None


def cmd_ask(args: argparse.Namespace) -> int:
    from rag.chain import RagPipeline

    problem = _check_api_key()
    if problem:
        print(f"\n  Cannot answer: {problem}")
        print("\n  Edit .env and set a real key. Only `ask` needs one --")
        print("  `ingest`, `inspect`, `eval` and the examples/ labs all run offline.\n")
        print(f'  Meanwhile, to see the retrieval half of this exact question:\n'
              f'    python main.py inspect "{args.question}"\n')
        return 1

    pipeline = RagPipeline(settings, corpus_for_bm25=_bm25_corpus())
    result = pipeline.answer(args.question)

    print("\n" + result.answer + "\n")
    print("Sources:")
    print(result.format_sources())
    print(f"\nDiagnostics: {result.diagnostics}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    """Show stage 1 vs stage 2 side by side. No LLM call, no API key needed."""
    from rag.retriever import build_retriever
    from rag.reranker import Reranker

    retriever = build_retriever(settings, documents=_bm25_corpus())
    candidates = retriever.invoke(args.question)

    print(f"\n=== Stage 1: retrieval ({len(candidates)} candidates) ===")
    for i, doc in enumerate(candidates, 1):
        preview = doc.page_content[:90].replace("\n", " ")
        print(f"{i:2}. {doc.metadata.get('source_name'):<28} {preview}...")

    reranked = Reranker(settings).rerank(args.question, candidates)
    print(f"\n=== Stage 2: after reranking (top {len(reranked)}) ===")
    for i, doc in enumerate(reranked, 1):
        preview = doc.page_content[:90].replace("\n", " ")
        print(
            f"{i:2}. [{doc.metadata.get('rerank_score')}] "
            f"{doc.metadata.get('source_name'):<28} {preview}..."
        )
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from pathlib import Path
    from rag.evaluate import evaluate_retrieval, load_cases

    cases = load_cases(Path(args.golden))
    print("\n--- with reranker ---")
    print(evaluate_retrieval(cases, settings, with_reranker=True).pretty())
    print("\n--- without reranker (same retrieval, raw order) ---")
    print(evaluate_retrieval(cases, settings, with_reranker=False).pretty())
    return 0


def main() -> int:
    _setup_logging()
    parser = argparse.ArgumentParser(description="Enterprise RAG reference system")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="build/refresh the index").set_defaults(fn=cmd_ingest)
    sub.add_parser("status", help="index health").set_defaults(fn=cmd_status)

    ask = sub.add_parser("ask", help="ask a question")
    ask.add_argument("question")
    ask.set_defaults(fn=cmd_ask)

    inspect = sub.add_parser("inspect", help="show retrieval vs reranking")
    inspect.add_argument("question")
    inspect.set_defaults(fn=cmd_inspect)

    ev = sub.add_parser("eval", help="score retrieval on a golden set")
    ev.add_argument("golden")
    ev.set_defaults(fn=cmd_eval)

    args = parser.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
