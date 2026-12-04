"""Qdrant pre-filtered retrieval followed by calibrated reranking."""

import math
import re
from typing import Protocol

from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models

from src.core.config import Settings, get_settings
from src.core.security import UserClaims
from src.core.telemetry import GUARDRAIL_TRIGGERS_TOTAL, LLM_TOKENS_TOTAL, RAG_STAGE_SECONDS
from src.etl.pipeline import Embedder

TOP_K = 20
TOP_N = 5
_STOPWORDS = {"a", "an", "and", "are", "can", "do", "for", "how", "in", "is", "of", "on", "the", "to", "what", "which", "with"}
_EXPANSIONS = {
    "stock": "inventory warehouse quantity",
    "sku": "inventory product",
    "specs": "technical specifications",
    "client": "customer account",
    "lead": "prospect customer",
    "ticket": "service issue escalation",
}


class RetrievedChunk(BaseModel):
    source_file: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    text: str = Field(min_length=1)
    department: str = Field(min_length=1)
    access_tier: int = Field(ge=1, le=4)
    vector_score: float
    rerank_score: float = Field(ge=0, le=1)


class RetrievalResult(BaseModel):
    query: str
    department: str = "unknown"
    rewritten_queries: list[str] = Field(default_factory=list)
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    abstained: bool = False
    refusal_reason: str | None = None


def _words(text: str) -> set[str]:
    return {
        word for word in re.findall(r"[a-z0-9]+", text.lower())
        if len(word) > 2 and word not in _STOPWORDS
    }


def _calibrate(score: float) -> float:
    numeric = float(score)
    return max(0.0, min(1.0, numeric)) if math.isfinite(numeric) else 0.0


def _openai_client(settings: Settings):
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is required when LLM_MODE=openai")
    from openai import OpenAI

    arguments = {"api_key": settings.openai_api_key}
    if settings.openai_base_url:
        arguments["base_url"] = settings.openai_base_url
    return OpenAI(**arguments)


def _record_usage(completion, department: str = "unknown") -> None:
    usage = getattr(completion, "usage", None)
    if usage is not None:
        LLM_TOKENS_TOTAL.labels(department, "prompt").inc(getattr(usage, "prompt_tokens", 0) or 0)
        LLM_TOKENS_TOTAL.labels(department, "completion").inc(getattr(usage, "completion_tokens", 0) or 0)


def rewrite_query(query: str, settings: Settings | None = None, llm_client=None, department: str = "unknown") -> str:
    settings = settings or get_settings()
    normalized = " ".join(query.split()).strip()
    if not normalized:
        raise ValueError("Query must not be blank")
    if settings.llm_mode == "mock":
        expansions = [_EXPANSIONS[word] for word in sorted(_words(normalized)) if word in _EXPANSIONS]
        return " ".join([normalized, *expansions]).strip()
    client = llm_client or _openai_client(settings)
    completion = client.chat.completions.create(
        model=settings.llm_model,
        temperature=0,
        messages=[
            {"role": "system", "content": "Rewrite the user's question as one concise document search query. Return only the query. Do not answer it."},
            {"role": "user", "content": normalized},
        ],
    )
    _record_usage(completion, department)
    rewritten = " ".join((completion.choices[0].message.content or "").split()).strip()
    return rewritten[:1000] or normalized


class Reranker(Protocol):
    def score(self, query: str, chunks: list[RetrievedChunk]) -> list[float]: ...


class MockReranker:
    """Offline query-token coverage with a small vector-score tie breaker."""

    def score(self, query: str, chunks: list[RetrievedChunk]) -> list[float]:
        terms = _words(query)
        if not terms:
            return [0.0] * len(chunks)
        scores = []
        for chunk in chunks:
            coverage = len(terms & _words(chunk.text)) / len(terms)
            scores.append(min(1.0, 0.9 * coverage + 0.1 * max(0.0, chunk.vector_score)))
        return scores


class CrossEncoderReranker:
    """Lazy local cross-encoder; model weights are only loaded in this mode."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def score(self, query: str, chunks: list[RetrievedChunk]) -> list[float]:
        if self._model is None:
            import torch
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, activation_fn=torch.nn.Sigmoid())
        scores = self._model.predict([(query, chunk.text) for chunk in chunks])
        return [_calibrate(score) for score in scores]


class RAGRetriever:
    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        embedder: Embedder,
        settings: Settings | None = None,
        reranker: Reranker | None = None,
        llm_client=None,
    ) -> None:
        self.client = client
        self.collection_name = collection_name
        self.embedder = embedder
        self.settings = settings or get_settings()
        self.reranker = reranker or (
            CrossEncoderReranker(self.settings.reranker_model)
            if self.settings.reranker_mode == "cross-encoder"
            else MockReranker()
        )
        self.llm_client = llm_client

    def retrieve(self, query: str, claims: UserClaims) -> RetrievalResult:
        with RAG_STAGE_SECONDS.labels("rewrite").time():
            rewritten = rewrite_query(query, self.settings, self.llm_client, claims.department)
        query_vector = self.embedder.encode([rewritten])[0]
        if len(query_vector) != self.embedder.dimension:
            raise ValueError("Query embedding dimension mismatch")
        access_filter = models.Filter(must=[
            models.FieldCondition(key="department", match=models.MatchValue(value=claims.department)),
            models.FieldCondition(key="access_tier", range=models.Range(lte=claims.clearance_tier)),
        ])
        with RAG_STAGE_SECONDS.labels("qdrant").time():
            points = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=access_filter,
                with_payload=True,
                limit=TOP_K,
            ).points
        candidates = []
        for point in points:
            payload = point.payload or {}
            # A malformed or unexpectedly unscoped payload must never reach synthesis.
            if payload.get("department") != claims.department:
                continue
            tier = payload.get("access_tier")
            if type(tier) is not int or not 1 <= tier <= claims.clearance_tier:
                continue
            try:
                candidates.append(RetrievedChunk(
                    source_file=payload["source_file"],
                    page_number=payload["page_number"],
                    text=payload["text"],
                    department=payload["department"],
                    access_tier=tier,
                    vector_score=float(point.score),
                    rerank_score=0,
                ))
            except (KeyError, TypeError, ValueError):
                continue
        if not candidates:
            GUARDRAIL_TRIGGERS_TOTAL.labels("rbac_empty").inc()
            return RetrievalResult(query=query, department=claims.department, rewritten_queries=[rewritten], abstained=True, refusal_reason="rbac_or_low_confidence")
        with RAG_STAGE_SECONDS.labels("rerank").time():
            scores = self.reranker.score(query, candidates)
        if len(scores) != len(candidates):
            raise ValueError("Reranker returned the wrong number of scores")
        for chunk, score in zip(candidates, scores):
            chunk.rerank_score = _calibrate(score)
        best = sorted(candidates, key=lambda chunk: chunk.rerank_score, reverse=True)[:TOP_N]
        if best[0].rerank_score < self.settings.min_rerank_score:
            GUARDRAIL_TRIGGERS_TOTAL.labels("low_confidence").inc()
            return RetrievalResult(query=query, department=claims.department, rewritten_queries=[rewritten], abstained=True, refusal_reason="rbac_or_low_confidence")
        return RetrievalResult(query=query, department=claims.department, rewritten_queries=[rewritten], chunks=best)
