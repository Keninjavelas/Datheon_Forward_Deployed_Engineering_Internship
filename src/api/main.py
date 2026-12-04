"""Application factory and dependency lifecycle."""

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path

from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator
from qdrant_client import QdrantClient

from src.agent.mock_erp_crm import MockERPCRMStore, create_router
from src.agent.orchestrator import AgentOrchestrator
from src.agent.tools import ToolExecutor
from src.api.routes import router as api_router
from src.core.config import Settings, get_settings
from src.core.qdrant_client import make_client
from src.core.telemetry import (
    AGENT_HITL_TOTAL,
    GUARDRAIL_TRIGGERS_TOTAL,
    LLM_TOKENS_TOTAL,
    RAG_STAGE_SECONDS,
)
from src.etl.pipeline import IngestionPipeline, MockEmbedder, SentenceTransformerEmbedder
from src.rag.generator import RAGGenerator, RAGService
from src.rag.retriever import CrossEncoderReranker, RAGRetriever, RetrievedChunk

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    qdrant_client: QdrantClient | None = None,
    state_store: MockERPCRMStore | None = None,
) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.store = state_store or MockERPCRMStore(settings.state_db_path)
        app.state.qdrant = qdrant_client or make_client(settings)
        app.state.pipeline = None
        app.state.rag = None
        embedder = (
            SentenceTransformerEmbedder(settings.embedding_model)
            if settings.embedding_mode == "sentence_transformer"
            else MockEmbedder()
        )
        try:
            pipeline = IngestionPipeline(app.state.qdrant, settings.qdrant_collection, embedder)
            if os.getenv("VERCEL") and settings.qdrant_url == ":memory:":
                if app.state.qdrant.count(collection_name=settings.qdrant_collection, exact=True).count == 0:
                    pipeline.ingest_file(
                        Path(__file__).with_name("demo_seed.md"),
                        department="Engineering",
                        access_tier=1,
                        source_file="demo_seed.md",
                    )
            reranker = (
                CrossEncoderReranker(settings.reranker_model)
                if settings.reranker_mode == "cross-encoder"
                else None
            )
            if reranker is not None:
                reranker.score("warm up", [RetrievedChunk(
                    source_file="warmup", page_number=1, text="warm up",
                    department="system", access_tier=1, vector_score=1, rerank_score=0,
                )])
            retriever = RAGRetriever(app.state.qdrant, settings.qdrant_collection, embedder, settings, reranker)
            app.state.pipeline = pipeline
            app.state.rag = RAGService(retriever, RAGGenerator(settings))
        except Exception:
            # Keep health endpoints available so readiness reports a degraded dependency.
            logger.exception("Qdrant or model initialization failed")
            app.state.pipeline = None
            app.state.rag = None
        app.state.agent = AgentOrchestrator(ToolExecutor(app.state.store), settings)
        for stage in ("rewrite", "qdrant", "rerank", "llm"):
            RAG_STAGE_SECONDS.labels(stage)
        for reason in ("rbac_empty", "low_confidence", "invalid_citation"):
            GUARDRAIL_TRIGGERS_TOTAL.labels(reason).inc(0)
        for token_type in ("prompt", "completion"):
            LLM_TOKENS_TOTAL.labels("unknown", token_type).inc(0)
        for decision in ("queued", "approved", "rejected"):
            AGENT_HITL_TOTAL.labels("none", decision).inc(0)
        try:
            yield
        finally:
            if qdrant_client is None:
                app.state.qdrant.close()
            if state_store is None:
                app.state.store.close()

    app = FastAPI(title="Bastion — Forward-Deployed AI Control Plane", lifespan=lifespan)
    app.include_router(api_router)
    app.include_router(create_router())
    Instrumentator(excluded_handlers=["/metrics"]).instrument(app).expose(
        app, endpoint="/metrics", include_in_schema=False
    )
    return app


app = create_app()
