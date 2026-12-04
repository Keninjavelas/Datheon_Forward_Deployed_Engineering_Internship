"""Authenticated API contracts and health probes."""

import json
import time
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.agent.orchestrator import AgentRunResult, ApprovalError
from src.core.security import AuthenticationError, UserClaims, create_dev_token, decode_bearer_token
from src.rag.generator import RAGResponse

router = APIRouter()
ALLOWED_SUFFIXES = {".pdf", ".csv", ".md", ".markdown"}
CONSOLE_PATH = Path(__file__).with_name("ui.html")


class StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IngestRequest(StrictRequest):
    paths: list[str] | None = None
    directory: str | None = None
    access_tier: int = Field(default=1, ge=1, le=4)
    document_date: str | None = None

    @model_validator(mode="after")
    def exactly_one_source(self):
        if (self.paths is None) == (self.directory is None):
            raise ValueError("Provide exactly one of paths or directory")
        if self.paths is not None and not self.paths:
            raise ValueError("paths must not be empty")
        return self

    @field_validator("document_date")
    @classmethod
    def valid_document_date(cls, value: str | None) -> str | None:
        if value is not None:
            date.fromisoformat(value)
        return value


class IngestResponse(BaseModel):
    files: int
    pages: int
    chunks: int
    elapsed_seconds: float
    chunks_per_second: float


class RAGQueryRequest(StrictRequest):
    question: str = Field(min_length=1, max_length=2000)


class AgentRunRequest(StrictRequest):
    request: str = Field(min_length=1, max_length=2000)


class DevTokenRequest(StrictRequest):
    user_id: str = Field(min_length=1, max_length=64)
    department: str = Field(min_length=1, max_length=64)
    clearance_tier: int = Field(ge=1, le=4)
    expires_minutes: int = Field(default=60, ge=1, le=1440)


class DevTokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    claims: UserClaims


class ApprovalRequest(StrictRequest):
    approved: bool


def get_claims(request: Request, authorization: Annotated[str | None, Header()] = None) -> UserClaims:
    try:
        return decode_bearer_token(authorization, settings=request.app.state.settings)
    except AuthenticationError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


def _require_qdrant(request: Request) -> None:
    if request.app.state.pipeline is None:
        raise HTTPException(status_code=503, detail="Qdrant ingestion and RAG are unavailable")


def _safe_path(root: Path, candidate: str) -> Path:
    requested = Path(candidate)
    resolved = (requested if requested.is_absolute() else root / requested).resolve()
    if not resolved.is_relative_to(root):
        raise HTTPException(status_code=403, detail="Ingestion path must stay within INGEST_ROOT")
    return resolved


def _ingest_files(root: Path, body: IngestRequest) -> list[Path]:
    if not root.is_dir():
        raise HTTPException(status_code=404, detail="INGEST_ROOT does not exist")
    if body.directory is not None:
        directory = _safe_path(root, body.directory)
        if not directory.is_dir():
            raise HTTPException(status_code=404, detail="Ingestion directory not found")
        files = [path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in ALLOWED_SUFFIXES]
    else:
        files = [_safe_path(root, candidate) for candidate in body.paths or []]
        if any(not path.is_file() for path in files):
            raise HTTPException(status_code=404, detail="Ingestion file not found")
        if any(path.suffix.lower() not in ALLOWED_SUFFIXES for path in files):
            raise HTTPException(status_code=400, detail="Unsupported ingestion file format")
    files = sorted({path.resolve() for path in files})
    if not files:
        raise HTTPException(status_code=400, detail="No supported documents found")
    if len(files) > 1000:
        raise HTTPException(status_code=413, detail="At most 1000 files may be ingested per request")
    for path in files:
        if not path.is_relative_to(root):
            raise HTTPException(status_code=403, detail="Ingestion path must stay within INGEST_ROOT")
    return files


@lru_cache(maxsize=1)
def _console_html() -> str:
    return CONSOLE_PATH.read_text(encoding="utf-8")


@router.get("/", include_in_schema=False, response_class=HTMLResponse)
def root() -> HTMLResponse:
    return HTMLResponse(_console_html())


@router.get("/health/live")
def live() -> dict:
    return {"status": "alive"}


@router.get("/health/ready")
def ready(request: Request):
    qdrant_ok = False
    try:
        request.app.state.qdrant.get_collections()
        qdrant_ok = request.app.state.pipeline is not None
    except Exception:
        pass
    state_ok = request.app.state.store.readiness_check()
    if qdrant_ok and state_ok:
        return {"status": "ready", "qdrant": "ok", "state_db": "ok"}
    return JSONResponse(
        status_code=503,
        content={"status": "degraded", "qdrant": "ok" if qdrant_ok else "unavailable", "state_db": "ok" if state_ok else "unavailable"},
    )


@router.post("/v1/dev/token", response_model=DevTokenResponse)
def dev_token(body: DevTokenRequest, request: Request):
    settings = request.app.state.settings
    if settings.llm_mode != "mock" and not settings.dev_mode:
        raise HTTPException(
            status_code=403,
            detail="Dev token minting is disabled unless LLM_MODE=mock or DEV_MODE is enabled",
        )
    token = create_dev_token(
        body.user_id,
        body.department,
        body.clearance_tier,
        expires_minutes=body.expires_minutes,
        settings=settings,
    )
    return DevTokenResponse(
        access_token=token,
        expires_in=body.expires_minutes * 60,
        claims=UserClaims(
            user_id=body.user_id,
            department=body.department,
            clearance_tier=body.clearance_tier,
        ),
    )


@router.post("/v1/ingest", response_model=IngestResponse)
def ingest(body: IngestRequest, request: Request, claims: Annotated[UserClaims, Depends(get_claims)]):
    _require_qdrant(request)
    if body.access_tier > claims.clearance_tier:
        raise HTTPException(status_code=403, detail="Cannot assign an access tier above caller clearance")
    root = request.app.state.settings.ingest_root.resolve()
    files = _ingest_files(root, body)
    started = time.perf_counter()
    results = [
        request.app.state.pipeline.ingest_file(
            path,
            claims.department,
            body.access_tier,
            source_file=path.relative_to(root).as_posix(),
            document_date=body.document_date,
        )
        for path in files
    ]
    elapsed = time.perf_counter() - started
    chunks = sum(result.chunks for result in results)
    return IngestResponse(
        files=len(files),
        pages=sum(result.pages for result in results),
        chunks=chunks,
        elapsed_seconds=round(elapsed, 4),
        chunks_per_second=round(chunks / elapsed, 2) if elapsed else 0,
    )


@router.post("/v1/rag/query", response_model=RAGResponse)
def rag_query(body: RAGQueryRequest, request: Request, claims: Annotated[UserClaims, Depends(get_claims)]):
    _require_qdrant(request)
    return request.app.state.rag.query(body.question, claims)


@router.post("/v1/agent/run", response_model=AgentRunResult)
def agent_run(body: AgentRunRequest, request: Request, claims: Annotated[UserClaims, Depends(get_claims)]):
    result = request.app.state.agent.run_agent(body.request, claims)
    for step in result.steps:
        try:
            observation = json.loads(step.observation)
        except json.JSONDecodeError:
            continue
        if isinstance(observation, dict) and observation.get("status_code") == 403:
            raise HTTPException(status_code=403, detail="ERP/CRM action is outside caller department")
    return result


@router.post("/v1/agent/approve/{approval_id}", response_model=AgentRunResult)
def approve(approval_id: str, body: ApprovalRequest, request: Request, claims: Annotated[UserClaims, Depends(get_claims)]):
    try:
        return request.app.state.agent.resolve_approval(approval_id, claims, body.approved)
    except ApprovalError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
