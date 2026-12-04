"""Shared metrics used by later RAG and agent phases."""

from prometheus_client import Counter, Histogram

RAG_STAGE_SECONDS = Histogram(
    "datheon_rag_stage_seconds",
    "RAG stage duration in seconds",
    ["stage"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 15.0, 30.0),
)
LLM_TOKENS_TOTAL = Counter(
    "datheon_llm_tokens_total", "LLM tokens by department and type", ["department", "token_type"]
)
AGENT_HITL_TOTAL = Counter(
    "datheon_agent_hitl_total", "Human approval decisions", ["tool_name", "decision"]
)
GUARDRAIL_TRIGGERS_TOTAL = Counter(
    "datheon_guardrail_triggers_total", "RAG guardrail refusals", ["reason"]
)
