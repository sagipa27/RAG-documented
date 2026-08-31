"""
Generation: assembling the prompt and answering with citations.

WHERE WE ARE IN THE PIPELINE
----------------------------
    query -> [retriever.py: recall 20] -> [reranker.py: precision 5] -> HERE

Everything upstream exists to make this step's context as small and as relevant
as possible. Generation quality is capped by retrieval quality: no prompt saves
you from context that does not contain the answer.

PROMPT DESIGN FOR GROUNDED ANSWERING - the four rules that matter
-----------------------------------------------------------------
1. GROUND EXPLICITLY. Tell the model to answer *only* from the context. Without
   it, the model blends context with parametric memory and you get answers that
   are right-sounding, uncited, and occasionally about a different product.
2. LICENSE THE REFUSAL. Explicitly permit "I don't know". Models will otherwise
   strain to produce *something*, and that something is a hallucination.
3. REQUIRE CITATIONS. Numbered sources with a citation per claim. This is not
   decoration: it makes answers auditable, makes hallucinations visible to the
   user, and is usually a compliance requirement in the enterprise.
4. STRUCTURE THE CONTEXT. Number each document and label it with its source.
   The model cannot cite what it cannot address.

TEMPERATURE 0. RAG answering is extraction and synthesis, not writing. You want
the same question to give the same answer tomorrow.

CONTEXT ORDERING - "lost in the middle"
---------------------------------------
Long-context models attend most reliably to the beginning and end of the
context and are weakest in the middle. With few, well-reranked documents this
barely matters; with 20 documents it does. The fix, if you need it, is to
interleave by rank so the strongest documents sit at both ends.

WHAT WE RETURN
--------------
Not just a string: the answer *plus* the source documents plus their rerank
scores. In production also log the query, the retrieved chunk ids, latency per
stage, and token counts. Without that trace you cannot debug a bad answer -
you will not know whether retrieval or generation failed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from .config import Settings, settings as default_settings
from .reranker import Reranker
from .retriever import build_retriever

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a precise enterprise knowledge assistant.

Rules:
1. Answer ONLY using the numbered context documents provided below.
2. If the context does not contain the answer, reply exactly:
   "I don't have enough information in the knowledge base to answer that."
   Do not use outside knowledge to fill the gap.
3. Cite the document number after every claim, like [1] or [2][3].
4. If sources disagree, say so and cite both.
5. Be concise and factual. No preamble, no speculation."""

USER_PROMPT = """Context documents:
{context}

Question: {question}

Answer (with citations):"""

PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", USER_PROMPT)]
)


@dataclass
class RagAnswer:
    """A traceable result, not just a string."""

    question: str
    answer: str
    sources: list[Document] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def format_sources(self) -> str:
        lines = []
        for i, doc in enumerate(self.sources, start=1):
            score = doc.metadata.get("rerank_score")
            score_txt = f" (score {score})" if score is not None else ""
            lines.append(
                f"[{i}] {doc.metadata.get('source_name', '?')}"
                f" / {doc.metadata.get('section') or '-'}{score_txt}"
            )
        return "\n".join(lines) or "(no sources)"


def build_llm(settings: Settings = default_settings) -> BaseChatModel:
    """
    Both branches return the same `BaseChatModel` interface, so the prompt, the
    chain and the evaluator are identical across providers. That is what makes
    "run the golden set against both and compare" a config change rather than a
    rewrite - and it is the main reason to route model calls through LangChain
    at all.
    """
    common = dict(
        temperature=settings.llm_temperature,
        timeout=settings.request_timeout_s,
        max_retries=settings.max_retries,
    )

    if settings.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=settings.llm_model, max_tokens=settings.llm_max_tokens, **common
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.llm_model, max_completion_tokens=settings.llm_max_tokens, **common
    )


def format_context(docs: list[Document]) -> str:
    """Number and label each document so the model can cite it."""
    blocks = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source_name", "unknown")
        section = doc.metadata.get("section")
        label = f"{source}" + (f" > {section}" if section else "")
        blocks.append(f"--- Document [{i}] (source: {label}) ---\n{doc.page_content}")
    return "\n\n".join(blocks)


class RagPipeline:
    """
    The full query-time pipeline, kept as an explicit object rather than a
    single LCEL one-liner.

    Why explicit? Because each stage is something you will want to inspect,
    time, log, cache or A/B test independently. A clever chained expression is
    shorter but hides exactly the seams you need in production.
    """

    def __init__(
        self,
        settings: Settings = default_settings,
        corpus_for_bm25: list[Document] | None = None,
    ) -> None:
        self.settings = settings
        self.retriever = build_retriever(settings, documents=corpus_for_bm25)
        self.reranker = Reranker(settings)
        self.llm = build_llm(settings)
        self.chain = PROMPT | self.llm

    def answer(
        self,
        question: str,
        metadata_filter: dict[str, Any] | None = None,
    ) -> RagAnswer:
        #* ---- Stage 1: RECALL (cheap, wide) ---------------------------------
        if metadata_filter:
            retriever = build_retriever(self.settings, metadata_filter=metadata_filter)
        else:
            retriever = self.retriever
        candidates = retriever.invoke(question)
        log.info("Retrieved %d candidates", len(candidates))

        #* ---- Stage 2: PRECISION (costly, narrow) ---------------------------
        docs = self.reranker.rerank(question, candidates)

        #! ---- Guardrail: nothing relevant -> REFUSE, do not generate --------
        #! This is the single biggest anti-hallucination lever in the system.
        if not docs:
            return RagAnswer(
                question=question,
                answer="I don't have enough information in the knowledge base to answer that.",
                sources=[],
                diagnostics={"retrieved": len(candidates), "kept": 0, "refused": True},
            )

        #* ---- Stage 3: grounded generation ----------------------------------
        response = self.chain.invoke(
            {"context": format_context(docs), "question": question}
        )

        return RagAnswer(
            question=question,
            answer=response.content if hasattr(response, "content") else str(response),
            sources=docs,
            diagnostics={
                "retrieved": len(candidates),
                "kept": len(docs),
                "config": self.settings.fingerprint(),
                "top_score": docs[0].metadata.get("rerank_score"),
            },
        )
