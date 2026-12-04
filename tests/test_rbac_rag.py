"""Offline security and grounding checks for the Phase 2 RAG pipeline."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import jwt
import pytest
from qdrant_client import QdrantClient

from src.core.config import Settings
from src.core.security import AuthenticationError, UserClaims, create_dev_token, decode_bearer_token
from src.etl.pipeline import IngestionPipeline, MockEmbedder
from src.rag.generator import Citation, RAGGenerator, RAGResponse, RAGService, verify_citations
from src.rag.retriever import RAGRetriever, rewrite_query


@pytest.fixture
def rag_stack(tmp_path: Path):
    documents = [
        ("engineering_public.md", "Engineering", 1, "# Gateway\nThe Aurora gateway status light turns blue when field sync succeeds."),
        ("engineering_secret.md", "Engineering", 3, "# Restricted specification\nThe Zephyr alloy specification requires cobalt coating for the prototype."),
        ("finance_public.md", "Finance", 1, "# Ledger\nThe Meridian invoice ledger closes on the last business day of each month."),
        ("finance_secret.md", "Finance", 4, "# Treasury\nThe Obsidian treasury passphrase is narwhal orchid for the sealed account."),
    ]
    client = QdrantClient(":memory:")
    embedder = MockEmbedder()
    pipeline = IngestionPipeline(client, "documents", embedder)
    for filename, department, tier, text in documents:
        path = tmp_path / filename
        path.write_text(text, encoding="utf-8")
        pipeline.ingest_file(path, department, tier, document_date="2026-01-01")
    settings = Settings(_env_file=None, llm_mode="mock", reranker_mode="mock", min_rerank_score=0.35)
    retriever = RAGRetriever(client, "documents", embedder, settings)
    generator = RAGGenerator(settings)
    yield client, retriever, generator
    client.close()


def test_authentication_rejects_missing_malformed_expired_and_invalid_tokens() -> None:
    secret = "a-long-random-secret-only-for-this-test"
    token = create_dev_token("u-1", "Engineering", 1, secret_key=secret)
    assert decode_bearer_token(f"Bearer {token}", secret_key=secret) == UserClaims(
        user_id="u-1", department="Engineering", clearance_tier=1
    )
    invalid_headers = [None, "", "Basic abc", "Bearer", "Bearer not-a-jwt", f"Bearer {token} extra"]
    for header in invalid_headers:
        with pytest.raises(AuthenticationError):
            decode_bearer_token(header, secret_key=secret)
    with pytest.raises(AuthenticationError):
        decode_bearer_token(f"Bearer {token}", secret_key="a-different-long-random-secret-for-test")
    payload = {"sub": "u-1", "user_id": "u-1", "department": "Engineering", "clearance_tier": 1}
    for tampered in [
        {**payload, "exp": datetime.now(timezone.utc) - timedelta(minutes=1)},
        payload,
        {**payload, "clearance_tier": 5, "exp": datetime.now(timezone.utc) + timedelta(minutes=1)},
        {**payload, "sub": "another-user", "exp": datetime.now(timezone.utc) + timedelta(minutes=1)},
    ]:
        signed = jwt.encode(tampered, secret, algorithm="HS256")
        with pytest.raises(AuthenticationError):
            decode_bearer_token(f"Bearer {signed}", secret_key=secret)


def test_cross_department_filter_applies_inside_qdrant(rag_stack, monkeypatch: pytest.MonkeyPatch) -> None:
    client, retriever, generator = rag_stack
    observed = []
    original = client.query_points

    def record_query(*args, **kwargs):
        observed.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(client, "query_points", record_query)
    claims = UserClaims(user_id="eng-admin", department="Engineering", clearance_tier=4)
    result = retriever.retrieve("What is the Obsidian treasury passphrase?", claims)
    assert result.chunks == [] and result.abstained
    answer = generator.generate(result)
    assert answer.grounded is False and answer.citations == []
    assert answer.refusal_reason == "rbac_or_low_confidence"
    assert len(observed) == 1
    assert observed[0]["limit"] == 20
    conditions = observed[0]["query_filter"].must
    assert len(conditions) == 2
    assert conditions[0].key == "department" and conditions[0].match.value == "Engineering"
    assert conditions[1].key == "access_tier" and conditions[1].range.lte == 4


def test_clearance_gate_and_valid_public_citation(rag_stack) -> None:
    client, retriever, generator = rag_stack
    claims = UserClaims(user_id="field-engineer", department="Engineering", clearance_tier=1)
    secret = retriever.retrieve("What does the Zephyr alloy specification require?", claims)
    assert secret.chunks == [] and generator.generate(secret).grounded is False
    public = retriever.retrieve("What is the Aurora gateway status light?", claims)
    assert public.chunks
    assert all(chunk.department == "Engineering" and chunk.access_tier == 1 for chunk in public.chunks)
    answer = generator.generate(public)
    assert answer.grounded is True
    assert len(answer.citations) == 1
    assert answer.citations[0].source_file == "Engineering/engineering_public.md"
    assert answer.citations[0].page_number == 1
    assert answer.citations[0].verbatim_quote.casefold() in public.chunks[0].text.casefold()
    matching, _ = client.scroll("documents", scroll_filter=None, limit=10, with_payload=True)
    assert all(point.payload["date"] == "2026-01-01" for point in matching)


def test_low_confidence_abstains_before_llm_call(rag_stack, monkeypatch: pytest.MonkeyPatch) -> None:
    _, retriever, _ = rag_stack
    claims = UserClaims(user_id="field-engineer", department="Engineering", clearance_tier=1)
    result = retriever.retrieve("galactic marmalade constellation", claims)
    assert result.chunks == [] and result.abstained
    generator = RAGGenerator(Settings(_env_file=None, llm_mode="openai", openai_api_key="dummy"))
    monkeypatch.setattr(generator, "_openai_synthesis", lambda _: pytest.fail("LLM must not be invoked"))
    response = generator.generate(result)
    assert response.grounded is False and response.refusal_reason == "rbac_or_low_confidence"


def test_fabricated_page_and_quote_are_blocked(rag_stack) -> None:
    _, retriever, _ = rag_stack
    claims = UserClaims(user_id="field-engineer", department="Engineering", clearance_tier=1)
    retrieval = retriever.retrieve("Aurora gateway status light", claims)
    valid = Citation(source_file=retrieval.chunks[0].source_file, page_number=1, verbatim_quote="The Aurora gateway status light turns blue")
    fake_page = Citation(source_file=valid.source_file, page_number=999, verbatim_quote=valid.verbatim_quote)
    fake_quote = Citation(source_file=valid.source_file, page_number=1, verbatim_quote="The status light turns ultraviolet")
    for citation in [fake_page, fake_quote]:
        unverified = RAGResponse(answer="Unsupported claim", citations=[citation], grounded=True)
        blocked = verify_citations(unverified, retrieval.chunks)
        assert blocked.grounded is False and blocked.refusal_reason == "invalid_citation"
        assert blocked.citations == []
    mixed = RAGResponse(answer="The light is blue", citations=[valid, fake_page], grounded=True)
    assert verify_citations(mixed, retrieval.chunks).citations == [valid]


def test_mocked_llm_hallucination_and_query_rewrite(rag_stack) -> None:
    _, retriever, _ = rag_stack
    assert "inventory warehouse quantity" in rewrite_query("  stock?  ", Settings(_env_file=None, llm_mode="mock"))
    claims = UserClaims(user_id="field-engineer", department="Engineering", clearance_tier=1)
    retrieval = retriever.retrieve("Aurora gateway status light", claims)
    generated = {"answer": "The light is red", "citations": [{"source_file": retrieval.chunks[0].source_file, "page_number": 999, "verbatim_quote": "The light is red"}], "grounded": True}
    completion = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(generated)))], usage=None)
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: completion)))
    generator = RAGGenerator(Settings(_env_file=None, llm_mode="openai", openai_api_key="dummy"), llm_client=fake_client)
    response = RAGService(retriever, generator).query("Aurora gateway status light", claims)
    assert response.grounded is False and response.refusal_reason == "invalid_citation"
    assert response.citations == []


def test_mocked_openai_answer_with_valid_quote_is_grounded(rag_stack) -> None:
    _, retriever, _ = rag_stack
    claims = UserClaims(user_id="field-engineer", department="Engineering", clearance_tier=1)
    retrieval = retriever.retrieve("Aurora gateway status light", claims)
    generated = {
        "answer": "The Aurora gateway status light turns blue after field sync.",
        "citations": [{
            "source_file": retrieval.chunks[0].source_file,
            "page_number": retrieval.chunks[0].page_number,
            "verbatim_quote": "The Aurora gateway status light turns blue",
        }],
        "grounded": True,
    }
    completion = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(generated)))], usage=None)
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: completion)))
    generator = RAGGenerator(Settings(_env_file=None, llm_mode="openai", openai_api_key="dummy"), llm_client=fake_client)
    response = generator.generate(retrieval)
    assert response.grounded is True and len(response.citations) == 1
    assert response.rewritten_queries == retrieval.rewritten_queries


def test_retrieval_keeps_only_top_five_after_reranking(tmp_path: Path) -> None:
    client = QdrantClient(":memory:")
    embedder = MockEmbedder()
    pipeline = IngestionPipeline(client, "documents", embedder)
    for index in range(8):
        path = tmp_path / f"gateway_{index}.md"
        path.write_text(f"# Gateway {index}\nAurora gateway status light turns blue in test station {index}.", encoding="utf-8")
        pipeline.ingest_file(path, "Engineering", 1)
    retriever = RAGRetriever(client, "documents", embedder, Settings(_env_file=None, llm_mode="mock"))
    result = retriever.retrieve(
        "Aurora gateway status light",
        UserClaims(user_id="field-engineer", department="Engineering", clearance_tier=1),
    )
    assert len(result.chunks) == 5
    assert all(chunk.department == "Engineering" for chunk in result.chunks)
    client.close()


def test_nonfinite_reranker_score_cannot_pass_confidence_gate(rag_stack) -> None:
    client, _, _ = rag_stack
    class NonfiniteReranker:
        def score(self, query, chunks):
            return [float("nan")] * len(chunks)

    retriever = RAGRetriever(
        client,
        "documents",
        MockEmbedder(),
        Settings(_env_file=None, llm_mode="mock"),
        reranker=NonfiniteReranker(),
    )
    result = retriever.retrieve(
        "Aurora gateway status light",
        UserClaims(user_id="field-engineer", department="Engineering", clearance_tier=1),
    )
    assert result.abstained and result.chunks == []
