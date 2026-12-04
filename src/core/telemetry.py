"""Shared metrics used by later RAG and agent phases."""

from prometheus_client import Counter, Histogram

RAG_STAGE_SECONDS = Histogram(
    "datheon_rag_stage_seconds", "RAG stage duration in seconds", ["stage"]
)
LLM_TOKENS_TOTAL = Counter(
    "datheon_llm_tokens_total", "LLM tokens by direction", ["direction"]
)
AGENT_HITL_TOTAL = Counter(
    "datheon_agent_hitl_total", "Human approval decisions", ["decision"]
)
RAG_GUARDRAIL_TOTAL = Counter(
    "datheon_rag_guardrail_total", "RAG guardrail refusals", ["reason"]
)
