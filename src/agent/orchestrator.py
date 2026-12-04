"""Traceable field-agent loop with owner-bound human approval for writes."""

import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import RLock
from typing import Literal

from pydantic import BaseModel, Field

from src.agent.tools import TOOL_SPECS, ToolExecutor
from src.core.config import Settings, get_settings
from src.core.security import UserClaims
from src.core.telemetry import AGENT_HITL_TOTAL, LLM_TOKENS_TOTAL


class AgentStep(BaseModel):
    step: int = Field(ge=1)
    thought: str = Field(min_length=1)
    action: str = Field(min_length=1)
    action_input: dict
    observation: str = Field(min_length=1)
    status: Literal["completed", "retried", "awaiting_approval", "error"]


class PendingApproval(BaseModel):
    approval_id: str
    user_id: str
    department: str
    tool_name: str
    tool_input: dict
    created_at: str
    status: Literal["pending", "approved", "rejected"] = "pending"


class AgentRunResult(BaseModel):
    run_id: str
    status: Literal["completed", "awaiting_approval", "failed"]
    final_answer: str
    steps: list[AgentStep] = Field(default_factory=list)
    pending_approval: PendingApproval | None = None


class ApprovalError(ValueError):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code


@dataclass(frozen=True)
class PlannedAction:
    name: str
    arguments: dict
    thought: str


def _reason(request: str) -> str:
    match = re.search(r"\b(?:because|reason\s*:)\s*(.+)$", request, re.IGNORECASE)
    return match.group(1).strip(" .") if match else ""


def _mock_plan(request: str) -> list[PlannedAction]:
    """Small deterministic planner for offline read and read-then-write flows."""
    lower = request.lower()
    lead = re.search(r"\bLEAD-[A-Z0-9-]+\b", request, re.IGNORECASE)
    sku = re.search(r"\bSKU-[A-Z0-9-]+\b", request, re.IGNORECASE)
    if lead:
        lead_id = lead.group().upper()
        actions = [PlannedAction("get_lead_details", {"lead_id": lead_id}, "Read the lead's current CRM state.")]
        if re.search(r"\b(update|change|set|mark)\b", lower):
            status_match = re.search(r"\bstatus\s+(?:to\s+)?([a-z_]+(?:\s+(?:won|lost))?)", lower)
            status = status_match.group(1).replace(" ", "_") if status_match else ""
            actions.append(PlannedAction(
                "update_lead_status",
                {"lead_id": lead_id, "new_status": status, "reason": _reason(request)},
                "Request approval before changing the CRM lead status.",
            ))
        return actions
    if sku:
        sku_value = sku.group().upper()
        actions = [PlannedAction("lookup_inventory", {"sku": sku_value}, "Read current inventory before taking action.")]
        if re.search(r"\b(adjust|increase|decrease|add|remove)\b", lower):
            delta_match = re.search(r"\b(?:by|delta(?:\s+of)?)\s*([+-]?\d+)\b", lower)
            delta = int(delta_match.group(1)) if delta_match else None
            if delta is not None and re.search(r"\b(decrease|remove)\b", lower):
                delta = -abs(delta)
            actions.append(PlannedAction(
                "adjust_inventory_stock",
                {"sku": sku_value, "delta": delta, "reason": _reason(request)},
                "Request approval before adjusting warehouse stock.",
            ))
        return actions
    if "ticket" in lower and re.search(r"\b(create|file)\b|\bopen\s+(?:a\s+)?ticket\b", lower):
        priority_match = re.search(r"\b(low|medium|high|critical)\b", lower)
        priority = priority_match.group(1) if priority_match else "medium"
        summary_match = re.search(r"\bticket\s*(?::|for)\s*(.+)$", request, re.IGNORECASE)
        summary = summary_match.group(1).strip() if summary_match else request.strip()
        return [PlannedAction("create_erp_ticket", {"priority": priority, "summary": summary}, "Request approval before creating an ERP ticket.")]
    if "ticket" in lower and re.search(r"\b(list|show|find|view)\b", lower):
        status_match = re.search(r"\b(open|in_progress|resolved)\b", lower)
        return [PlannedAction(
            "list_department_tickets",
            {"status": status_match.group(1) if status_match else None},
            "Read tickets scoped to the caller's department.",
        )]
    return []


def _repair_arguments(arguments: dict) -> dict | None:
    repaired = dict(arguments)
    for key in ("sku", "lead_id"):
        if isinstance(repaired.get(key), str):
            repaired[key] = repaired[key].strip().upper()
    if isinstance(repaired.get("new_status"), str):
        repaired["new_status"] = repaired["new_status"].strip().lower().replace(" ", "_")
    return repaired if repaired != arguments else None


class AgentOrchestrator:
    def __init__(
        self,
        executor: ToolExecutor,
        settings: Settings | None = None,
        llm_client=None,
        max_turns: int = 8,
    ) -> None:
        self.executor = executor
        self.settings = settings or get_settings()
        self.llm_client = llm_client
        self.max_turns = max_turns
        self._lock = RLock()
        self._runs: dict[str, AgentRunResult] = {}
        self._pending: dict[str, PendingApproval] = {}

    @staticmethod
    def _step(steps: list[AgentStep], thought: str, name: str, arguments: dict, observation: str, status: str) -> None:
        steps.append(AgentStep(
            step=len(steps) + 1,
            thought=thought,
            action=name,
            action_input=dict(arguments),
            observation=observation,
            status=status,
        ))

    def _save(self, result: AgentRunResult) -> AgentRunResult:
        with self._lock:
            self._runs[result.run_id] = result.model_copy(deep=True)
            approval_id = result.pending_approval.approval_id if result.pending_approval else None
            self.executor.store.save_agent_run(result.run_id, approval_id, result.model_dump_json())
        return result.model_copy(deep=True)

    def _process_action(
        self,
        run_id: str,
        steps: list[AgentStep],
        action: PlannedAction,
        claims: UserClaims,
        *,
        allow_mock_repair: bool,
    ) -> tuple[str, str, AgentRunResult | None]:
        arguments, error = self.executor.validate(action.name, action.arguments, claims)
        action_input = dict(action.arguments)
        if error is not None:
            self._step(steps, action.thought, action.name, action_input, error.observation, "error")
            if allow_mock_repair and error.error_type == "validation_error":
                repaired = _repair_arguments(action_input)
                if repaired is not None:
                    action_input = repaired
                    arguments, error = self.executor.validate(action.name, repaired, claims)
                    if error is not None:
                        self._step(steps, "Validated corrected arguments.", action.name, repaired, error.observation, "error")
            if error is not None:
                return "error", error.observation, None
        spec = TOOL_SPECS[action.name]
        if spec.kind == "sensitive_write":
            pending = PendingApproval(
                approval_id=str(uuid.uuid4()),
                user_id=claims.user_id,
                department=claims.department,
                tool_name=action.name,
                tool_input=arguments.model_dump(),
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            observation = json.dumps({"approval_id": pending.approval_id, "status": "awaiting_approval"})
            self._step(steps, action.thought, action.name, pending.tool_input, observation, "awaiting_approval")
            result = AgentRunResult(
                run_id=run_id,
                status="awaiting_approval",
                final_answer=f"Approval required before {action.name} can execute.",
                steps=steps,
                pending_approval=pending,
            )
            with self._lock:
                self._pending[pending.approval_id] = pending.model_copy(deep=True)
                self.executor.store.save_pending_approval(
                    pending.approval_id, run_id, pending.status, pending.model_dump_json()
                )
                self._save(result)
            AGENT_HITL_TOTAL.labels(action.name, "queued").inc()
            return "awaiting_approval", observation, result.model_copy(deep=True)
        execution = self.executor.execute(action.name, arguments.model_dump(), claims)
        for event in execution.events:
            thought = "Retrying a transient tool failure." if event.status == "retried" else action.thought
            self._step(steps, thought, action.name, arguments.model_dump(), event.observation, event.status)
        return ("continue" if execution.success else "error"), execution.observation, None

    def run_agent(
        self,
        request: str,
        claims: UserClaims,
        planned_actions: list[PlannedAction] | None = None,
    ) -> AgentRunResult:
        run_id = str(uuid.uuid4())
        if self.settings.llm_mode == "openai" and planned_actions is None:
            return self._run_openai(run_id, request, claims)
        actions = planned_actions if planned_actions is not None else _mock_plan(request)
        steps: list[AgentStep] = []
        if not actions:
            self._step(steps, "Identify an available ERP or CRM workflow.", "plan", {"request": request}, "No supported tool intent found.", "error")
            return self._save(AgentRunResult(run_id=run_id, status="failed", final_answer="No supported ERP/CRM action found.", steps=steps))
        last_observation = ""
        for action in actions:
            outcome, last_observation, pending = self._process_action(run_id, steps, action, claims, allow_mock_repair=True)
            if pending is not None:
                return pending
            if outcome == "error":
                return self._save(AgentRunResult(run_id=run_id, status="failed", final_answer=last_observation, steps=steps))
        return self._save(AgentRunResult(run_id=run_id, status="completed", final_answer=last_observation, steps=steps))

    def _openai_client(self):
        if self.llm_client is not None:
            return self.llm_client
        if not self.settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_MODE=openai")
        from openai import OpenAI

        options = {"api_key": self.settings.openai_api_key}
        if self.settings.openai_base_url:
            options["base_url"] = self.settings.openai_base_url
        return OpenAI(**options)

    def _run_openai(self, run_id: str, request: str, claims: UserClaims) -> AgentRunResult:
        steps: list[AgentStep] = []
        messages: list[dict] = [
            {"role": "system", "content": (
                "You are a field operations assistant. Use the provided ERP/CRM tools when needed. "
                "Read actions can run immediately. Every write requires human approval and will pause. "
                "If a tool returns a validation error, correct arguments and try again. "
                f"Caller: {claims.user_id}; department: {claims.department}."
            )},
            {"role": "user", "content": request},
        ]
        try:
            client = self._openai_client()
            for _ in range(self.max_turns):
                completion = client.chat.completions.create(
                    model=self.settings.llm_model,
                    messages=messages,
                    tools=self.executor.definitions(),
                    tool_choice="auto",
                    temperature=0,
                )
                usage = getattr(completion, "usage", None)
                if usage is not None:
                    LLM_TOKENS_TOTAL.labels(claims.department, "prompt").inc(getattr(usage, "prompt_tokens", 0) or 0)
                    LLM_TOKENS_TOTAL.labels(claims.department, "completion").inc(getattr(usage, "completion_tokens", 0) or 0)
                message = completion.choices[0].message
                tool_calls = message.tool_calls or []
                if not tool_calls:
                    answer = (message.content or "").strip() or "No further action required."
                    return self._save(AgentRunResult(run_id=run_id, status="completed", final_answer=answer, steps=steps))
                messages.append({
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": [
                        {"id": call.id, "type": "function", "function": {"name": call.function.name, "arguments": call.function.arguments}}
                        for call in tool_calls
                    ],
                })
                for call in tool_calls:
                    try:
                        arguments = json.loads(call.function.arguments)
                        if not isinstance(arguments, dict):
                            raise ValueError("Tool arguments must be a JSON object")
                    except (ValueError, TypeError):
                        observation = json.dumps({"error": "validation_error", "detail": "Tool arguments must be valid JSON object"})
                        self._step(steps, "Validate model-supplied tool arguments.", call.function.name, {}, observation, "error")
                        messages.append({"role": "tool", "tool_call_id": call.id, "content": observation})
                        continue
                    action = PlannedAction(call.function.name, arguments, f"Use {call.function.name} for the field request.")
                    outcome, observation, pending = self._process_action(run_id, steps, action, claims, allow_mock_repair=False)
                    if pending is not None:
                        return pending
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": observation})
            self._step(steps, "Stop after the configured tool-call limit.", "plan", {}, "Maximum agent turns reached.", "error")
            return self._save(AgentRunResult(run_id=run_id, status="failed", final_answer="Maximum agent turns reached.", steps=steps))
        except Exception as exc:
            observation = json.dumps({"error": "provider_error", "type": type(exc).__name__})
            self._step(steps, "Call the configured LLM provider.", "llm", {}, observation, "error")
            return self._save(AgentRunResult(run_id=run_id, status="failed", final_answer=observation, steps=steps))

    def resolve_approval(self, approval_id: str, claims: UserClaims, approved: bool) -> AgentRunResult:
        with self._lock:
            pending = self._pending.get(approval_id)
            if pending is None:
                stored_pending = self.executor.store.load_pending_approval(approval_id)
                pending = PendingApproval.model_validate(stored_pending) if stored_pending else None
            if pending is None:
                raise ApprovalError(404, "Approval request not found")
            if pending.user_id != claims.user_id or pending.department != claims.department:
                raise ApprovalError(403, "Approval belongs to another user or department")
            if pending.status != "pending":
                raise ApprovalError(409, "Approval has already been resolved")
            stored_run = self.executor.store.load_agent_run_by_approval(approval_id)
            run = AgentRunResult.model_validate(stored_run) if stored_run else None
            if run is None:
                raise ApprovalError(500, "Approval run is missing")
            if not approved:
                pending.status = "rejected"
                self._step(run.steps, "Honor the human rejection.", pending.tool_name, pending.tool_input, "Write cancelled; ERP/CRM state unchanged.", "completed")
                run.status = "completed"
                run.final_answer = "Action cancelled by the approver."
                run.pending_approval = pending.model_copy(deep=True)
                self.executor.store.save_pending_approval(approval_id, run.run_id, pending.status, pending.model_dump_json())
                AGENT_HITL_TOTAL.labels(pending.tool_name, "rejected").inc()
                return self._save(run)
            execution = self.executor.execute(pending.tool_name, pending.tool_input, claims, allow_sensitive_write=True)
            for event in execution.events:
                thought = "Retry the approved write after a transient failure." if event.status == "retried" else "Execute the human-approved write."
                self._step(run.steps, thought, pending.tool_name, pending.tool_input, event.observation, event.status)
            if execution.success:
                pending.status = "approved"
                run.status = "completed"
                run.final_answer = execution.observation
                self.executor.store.save_pending_approval(approval_id, run.run_id, pending.status, pending.model_dump_json())
                AGENT_HITL_TOTAL.labels(pending.tool_name, "approved").inc()
            else:
                run.status = "failed"
                run.final_answer = execution.observation
            run.pending_approval = pending.model_copy(deep=True)
            return self._save(run)
