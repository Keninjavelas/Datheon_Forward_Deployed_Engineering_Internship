"""Grounded synthesis with deterministic source-page and quote verification."""

import json
import re

from pydantic import BaseModel, Field, ValidationError

from src.core.config import Settings, get_settings
from src.core.telemetry import GUARDRAIL_TRIGGERS_TOTAL, RAG_STAGE_SECONDS
from src.rag.retriever import (
    RAGRetriever,
    RetrievalResult,
    RetrievedChunk,
    _openai_client,
    _record_usage,
)

ABSTENTION_ANSWER = "Insufficient authorized documentation to answer this query."


class Citation(BaseModel):
    source_file: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    verbatim_quote: str = Field(min_length=1)


class RAGResponse(BaseModel):
    answer: str = Field(min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    grounded: bool
    refusal_reason: str | None = None
    rewritten_queries: list[str] = Field(default_factory=list)


def _normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def _refusal(reason: str, rewritten_queries: list[str]) -> RAGResponse:
    return RAGResponse(
        answer=ABSTENTION_ANSWER,
        citations=[],
        grounded=False,
        refusal_reason=reason,
        rewritten_queries=rewritten_queries,
    )


def verify_citations(response: RAGResponse, retrieved_chunks: list[RetrievedChunk]) -> RAGResponse:
    """Remove citations without an authorized page and an exact contextual quote."""
    valid = []
    for citation in response.citations:
        quote = _normalized(citation.verbatim_quote)
        if quote and any(
            chunk.source_file == citation.source_file
            and chunk.page_number == citation.page_number
            and quote in _normalized(chunk.text)
            for chunk in retrieved_chunks
        ):
            valid.append(citation)
    if not valid:
        GUARDRAIL_TRIGGERS_TOTAL.labels("invalid_citation").inc()
        return _refusal("invalid_citation", response.rewritten_queries)
    return response.model_copy(update={"citations": valid})


class RAGGenerator:
    def __init__(self, settings: Settings | None = None, llm_client=None) -> None:
        self.settings = settings or get_settings()
        self.llm_client = llm_client

    def generate(self, retrieval: RetrievalResult) -> RAGResponse:
        if not retrieval.chunks or retrieval.abstained:
            return _refusal("rbac_or_low_confidence", retrieval.rewritten_queries)
        with RAG_STAGE_SECONDS.labels("llm").time():
            if self.settings.llm_mode == "mock":
                response = self._mock_synthesis(retrieval)
            else:
                response = self._openai_synthesis(retrieval)
        return verify_citations(response, retrieval.chunks)

    def _mock_synthesis(self, retrieval: RetrievalResult) -> RAGResponse:
        chunk = retrieval.chunks[0]
        first_sentence = re.split(r"(?<=[.!?])\s+", chunk.text.strip(), maxsplit=1)[0]
        quote = first_sentence[:280].strip()
        return RAGResponse(
            answer=quote,
            citations=[Citation(source_file=chunk.source_file, page_number=chunk.page_number, verbatim_quote=quote)],
            grounded=True,
            rewritten_queries=retrieval.rewritten_queries,
        )

    def _openai_synthesis(self, retrieval: RetrievalResult) -> RAGResponse:
        client = self.llm_client or _openai_client(self.settings)
        context = [
            {"source_file": chunk.source_file, "page_number": chunk.page_number, "text": chunk.text}
            for chunk in retrieval.chunks
        ]
        completion = client.chat.completions.create(
            model=self.settings.llm_model,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer only from the supplied context. Return one JSON object with fields "
                        "answer (string), citations (list of objects with source_file, page_number, "
                        "verbatim_quote), grounded (boolean), refusal_reason (string or null). "
                        "Every quote must be copied exactly from its cited context page. "
                        "If the context does not answer the question, set grounded=false and citations=[]."
                    ),
                },
                {"role": "user", "content": json.dumps({"question": retrieval.query, "context": context})},
            ],
        )
        _record_usage(completion, retrieval.department)
        try:
            content = completion.choices[0].message.content or ""
            response = RAGResponse.model_validate_json(content)
        except (IndexError, ValidationError, ValueError):
            GUARDRAIL_TRIGGERS_TOTAL.labels("invalid_generation").inc()
            return _refusal("invalid_generation", retrieval.rewritten_queries)
        response.rewritten_queries = retrieval.rewritten_queries
        if not response.grounded:
            return _refusal(response.refusal_reason or "model_abstained", retrieval.rewritten_queries)
        return response


class RAGService:
    """Small composition layer for the Phase 4 API."""

    def __init__(self, retriever: RAGRetriever, generator: RAGGenerator) -> None:
        self.retriever = retriever
        self.generator = generator

    def query(self, question: str, claims) -> RAGResponse:
        return self.generator.generate(self.retriever.retrieve(question, claims))
