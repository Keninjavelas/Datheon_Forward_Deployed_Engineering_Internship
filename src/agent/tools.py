"""Typed ERP/CRM tool registry, validation, and bounded transient retries."""

import json
import random
import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.agent.mock_erp_crm import ERPCRMError, MockERPCRMStore
from src.core.security import UserClaims

LeadStatus = Literal["new", "qualified", "proposal", "closed_won", "closed_lost"]
TicketPriority = Literal["low", "medium", "high", "critical"]
TicketStatus = Literal["open", "in_progress", "resolved"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class LookupInventoryInput(StrictModel):
    sku: str = Field(pattern=r"^SKU-[A-Z]{3}-[0-9]{3}$")


class InventoryLookupOutput(StrictModel):
    sku: str
    name: str
    department: str
    stock_qty: int = Field(ge=0)
    unit_price: Decimal = Field(ge=0)
    reorder_threshold: int = Field(ge=0)
    needs_reorder: bool


class GetLeadDetailsInput(StrictModel):
    lead_id: str = Field(pattern=r"^LEAD-[A-Z]{3}-[0-9]{3}$")


class LeadDetailsOutput(StrictModel):
    lead_id: str
    company: str
    owner_department: str
    status: LeadStatus
    deal_value: Decimal = Field(ge=0)
    notes: str


class ListDepartmentTicketsInput(StrictModel):
    status: TicketStatus | None = None


class TicketOutput(StrictModel):
    ticket_id: str
    department: str
    priority: TicketPriority
    summary: str
    status: TicketStatus


class ListDepartmentTicketsOutput(StrictModel):
    tickets: list[TicketOutput]


class UpdateLeadStatusInput(GetLeadDetailsInput):
    new_status: LeadStatus
    reason: str = Field(min_length=5, max_length=500)

    @field_validator("reason")
    @classmethod
    def reason_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("reason must not be blank")
        return value.strip()


class UpdateLeadStatusOutput(LeadDetailsOutput):
    pass


class AdjustInventoryStockInput(LookupInventoryInput):
    delta: int = Field(ge=-100000, le=100000)
    reason: str = Field(min_length=5, max_length=500)

    @field_validator("delta")
    @classmethod
    def delta_not_zero(cls, value: int) -> int:
        if value == 0:
            raise ValueError("delta must not be zero")
        return value

    @field_validator("reason")
    @classmethod
    def reason_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("reason must not be blank")
        return value.strip()


class AdjustInventoryStockOutput(InventoryLookupOutput):
    pass


class CreateERPTicketInput(StrictModel):
    priority: TicketPriority
    summary: str = Field(min_length=8, max_length=500)

    @field_validator("summary")
    @classmethod
    def summary_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("summary must not be blank")
        return value.strip()


class CreateERPTicketOutput(TicketOutput):
    pass


@dataclass(frozen=True)
class ToolSpec:
    name: str
    kind: Literal["read", "sensitive_write"]
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    description: str


TOOL_SPECS = {
    spec.name: spec for spec in [
        ToolSpec("lookup_inventory", "read", LookupInventoryInput, InventoryLookupOutput, "Look up stock quantity, price, and reorder status for a SKU in the caller's department."),
        ToolSpec("get_lead_details", "read", GetLeadDetailsInput, LeadDetailsOutput, "Read a CRM lead belonging to the caller's department."),
        ToolSpec("list_department_tickets", "read", ListDepartmentTicketsInput, ListDepartmentTicketsOutput, "List the caller's department tickets, optionally filtered by status."),
        ToolSpec("update_lead_status", "sensitive_write", UpdateLeadStatusInput, UpdateLeadStatusOutput, "Change a CRM lead's status after human approval."),
        ToolSpec("adjust_inventory_stock", "sensitive_write", AdjustInventoryStockInput, AdjustInventoryStockOutput, "Adjust stock quantity after human approval."),
        ToolSpec("create_erp_ticket", "sensitive_write", CreateERPTicketInput, CreateERPTicketOutput, "Create a support or operations ticket after human approval."),
    ]
}


@dataclass(frozen=True)
class ToolEvent:
    status: Literal["completed", "retried", "error"]
    observation: str


@dataclass
class ToolExecutionResult:
    success: bool
    observation: str
    data: BaseModel | None = None
    events: list[ToolEvent] = field(default_factory=list)
    error_type: str | None = None


def _error_observation(error: str, detail: str, status_code: int | None = None) -> str:
    payload = {"error": error, "detail": detail}
    if status_code is not None:
        payload["status_code"] = status_code
    return json.dumps(payload, sort_keys=True)


class ToolExecutor:
    def __init__(self, store: MockERPCRMStore, max_attempts: int = 3, base_delay: float = 0.05) -> None:
        if max_attempts < 1 or base_delay < 0:
            raise ValueError("max_attempts must be positive and base_delay nonnegative")
        self.store = store
        self.max_attempts = max_attempts
        self.base_delay = base_delay

    @staticmethod
    def definitions() -> list[dict]:
        return [
            {"type": "function", "function": {"name": spec.name, "description": spec.description, "parameters": spec.input_model.model_json_schema()}}
            for spec in TOOL_SPECS.values()
        ]

    def validate(self, name: str, raw_arguments: dict, claims: UserClaims) -> tuple[BaseModel | None, ToolExecutionResult | None]:
        spec = TOOL_SPECS.get(name)
        if spec is None:
            observation = _error_observation("unknown_tool", f"Unknown tool: {name}")
            return None, ToolExecutionResult(False, observation, events=[ToolEvent("error", observation)], error_type="unknown_tool")
        try:
            arguments = spec.input_model.model_validate(raw_arguments)
        except ValidationError as exc:
            detail = json.dumps(exc.errors(include_url=False), default=str)
            observation = _error_observation("validation_error", detail)
            return None, ToolExecutionResult(False, observation, events=[ToolEvent("error", observation)], error_type="validation_error")
        if spec.kind == "sensitive_write":
            try:
                self.store.check_write_access(name, arguments.model_dump(), claims)
            except ERPCRMError as exc:
                observation = _error_observation("authorization_error" if exc.status_code == 403 else "tool_error", exc.detail, exc.status_code)
                return None, ToolExecutionResult(False, observation, events=[ToolEvent("error", observation)], error_type="authorization_error" if exc.status_code == 403 else "tool_error")
        return arguments, None

    def execute(
        self,
        name: str,
        raw_arguments: dict,
        claims: UserClaims,
        *,
        allow_sensitive_write: bool = False,
    ) -> ToolExecutionResult:
        arguments, error = self.validate(name, raw_arguments, claims)
        if error is not None:
            return error
        spec = TOOL_SPECS[name]
        if spec.kind == "sensitive_write" and not allow_sensitive_write:
            observation = _error_observation("approval_required", "Sensitive write must be approved before execution")
            return ToolExecutionResult(False, observation, events=[ToolEvent("error", observation)], error_type="approval_required")
        handler = getattr(self.store, name)
        events: list[ToolEvent] = []
        for attempt in range(1, self.max_attempts + 1):
            try:
                raw_output = handler(**arguments.model_dump(), claims=claims)
                output = spec.output_model.model_validate(raw_output)
                observation = output.model_dump_json()
                events.append(ToolEvent("completed", observation))
                return ToolExecutionResult(True, observation, data=output, events=events)
            except ValidationError as exc:
                observation = _error_observation("tool_output_validation", str(exc))
                events.append(ToolEvent("error", observation))
                return ToolExecutionResult(False, observation, events=events, error_type="tool_output_validation")
            except (ERPCRMError, TimeoutError, httpx.TimeoutException, httpx.HTTPStatusError) as exc:
                status_code = exc.status_code if isinstance(exc, ERPCRMError) else (
                    exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                )
                retryable = status_code in {429, 503} or isinstance(exc, (TimeoutError, httpx.TimeoutException))
                error_type = "transient_error" if retryable else "authorization_error" if status_code == 403 else "tool_error"
                observation = _error_observation(error_type, str(exc), status_code)
                if retryable and attempt < self.max_attempts:
                    events.append(ToolEvent("retried", observation))
                    delay = self.base_delay * (2 ** (attempt - 1)) + random.uniform(0, self.base_delay / 4)
                    time.sleep(delay)
                    continue
                events.append(ToolEvent("error", observation))
                return ToolExecutionResult(False, observation, events=events, error_type=error_type)
        raise AssertionError("Retry loop must return")
