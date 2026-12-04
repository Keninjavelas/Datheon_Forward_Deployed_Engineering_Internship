"""Thread-safe mock ERP/CRM state and authenticated read-only REST router."""

from copy import deepcopy
from decimal import Decimal
from threading import RLock
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query

from src.core.security import AuthenticationError, UserClaims, decode_bearer_token


class ERPCRMError(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class MockERPCRMStore:
    """All entity access is scoped by the caller's signed department claim."""

    def __init__(self) -> None:
        self._lock = RLock()
        self.reset_state()

    def reset_state(self) -> None:
        with self._lock:
            self.inventory = {
                "SKU-ENG-001": {"sku": "SKU-ENG-001", "name": "Field gateway kit", "department": "Engineering", "stock_qty": 12, "unit_price": Decimal("849.00"), "reorder_threshold": 5},
                "SKU-FIN-001": {"sku": "SKU-FIN-001", "name": "Secure receipt scanner", "department": "Finance", "stock_qty": 8, "unit_price": Decimal("299.00"), "reorder_threshold": 3},
                "SKU-OPS-001": {"sku": "SKU-OPS-001", "name": "Site safety pack", "department": "Operations", "stock_qty": 30, "unit_price": Decimal("125.00"), "reorder_threshold": 10},
            }
            self.leads = {
                "LEAD-ENG-001": {"lead_id": "LEAD-ENG-001", "company": "Aurora Systems", "owner_department": "Engineering", "status": "new", "deal_value": Decimal("125000.00"), "notes": "Pilot deployment requested."},
                "LEAD-FIN-001": {"lead_id": "LEAD-FIN-001", "company": "Meridian Capital", "owner_department": "Finance", "status": "qualified", "deal_value": Decimal("90000.00"), "notes": "Compliance review pending."},
                "LEAD-OPS-001": {"lead_id": "LEAD-OPS-001", "company": "Harbor Logistics", "owner_department": "Operations", "status": "proposal", "deal_value": Decimal("78000.00"), "notes": "Regional rollout proposal."},
            }
            self.tickets = {
                "TICKET-ENG-001": {"ticket_id": "TICKET-ENG-001", "department": "Engineering", "priority": "high", "summary": "Gateway telemetry intermittent", "status": "open"},
                "TICKET-FIN-001": {"ticket_id": "TICKET-FIN-001", "department": "Finance", "priority": "medium", "summary": "Invoice export delayed", "status": "open"},
                "TICKET-OPS-001": {"ticket_id": "TICKET-OPS-001", "department": "Operations", "priority": "low", "summary": "Safety pack replenishment", "status": "in_progress"},
            }
            self._ticket_sequence = {"Engineering": 1, "Finance": 1, "Operations": 1}
            self.audit_log: list[dict] = []
            self._fault_budget: dict[tuple[str, str], tuple[int, int]] = {}
            self._fault_initialized: set[tuple[str, str]] = set()

    def set_transient_failures(
        self, operation: str, count: int, *, user_id: str = "*", status_code: int = 503
    ) -> None:
        if count < 0 or status_code not in {429, 503}:
            raise ValueError("Fault count must be nonnegative and status must be 429 or 503")
        with self._lock:
            key = (operation, user_id)
            self._fault_budget[key] = (count, status_code)
            self._fault_initialized.add(key)

    def _maybe_fail(
        self, operation: str, claims: UserClaims, simulate_transient_failures: int = 0
    ) -> None:
        if simulate_transient_failures < 0:
            raise ValueError("simulate_transient_failures must be nonnegative")
        specific = (operation, claims.user_id)
        if simulate_transient_failures and specific not in self._fault_initialized:
            self._fault_budget[specific] = (simulate_transient_failures, 503)
            self._fault_initialized.add(specific)
        key = specific if specific in self._fault_budget else (operation, "*")
        remaining, status_code = self._fault_budget.get(key, (0, 503))
        if remaining > 0:
            self._fault_budget[key] = (remaining - 1, status_code)
            raise ERPCRMError(status_code, f"Simulated transient {operation} failure")

    @staticmethod
    def _require_department(owner: str, claims: UserClaims) -> None:
        if owner != claims.department:
            raise ERPCRMError(403, "Entity belongs to another department")

    @staticmethod
    def _require_entity(items: dict, key: str) -> dict:
        try:
            return items[key]
        except KeyError as exc:
            raise ERPCRMError(404, "Entity not found") from exc

    def lookup_inventory(
        self, sku: str, claims: UserClaims, simulate_transient_failures: int = 0
    ) -> dict:
        with self._lock:
            item = self._require_entity(self.inventory, sku)
            self._require_department(item["department"], claims)
            self._maybe_fail("lookup_inventory", claims, simulate_transient_failures)
            result = deepcopy(item)
            result["needs_reorder"] = result["stock_qty"] <= result["reorder_threshold"]
            return result

    def get_lead_details(
        self, lead_id: str, claims: UserClaims, simulate_transient_failures: int = 0
    ) -> dict:
        with self._lock:
            lead = self._require_entity(self.leads, lead_id)
            self._require_department(lead["owner_department"], claims)
            self._maybe_fail("get_lead_details", claims, simulate_transient_failures)
            return deepcopy(lead)

    def list_department_tickets(
        self, claims: UserClaims, status: str | None = None, simulate_transient_failures: int = 0
    ) -> dict:
        with self._lock:
            self._maybe_fail("list_department_tickets", claims, simulate_transient_failures)
            return {"tickets": [
                deepcopy(ticket) for ticket in self.tickets.values()
                if ticket["department"] == claims.department
                and (ticket["status"] in {"open", "in_progress"} if status is None else ticket["status"] == status)
            ]}

    def check_write_access(self, tool_name: str, arguments: dict, claims: UserClaims) -> None:
        """Authorize the target before storing an approval request; do not mutate it."""
        with self._lock:
            if tool_name == "update_lead_status":
                lead = self._require_entity(self.leads, arguments["lead_id"])
                self._require_department(lead["owner_department"], claims)
            elif tool_name == "adjust_inventory_stock":
                item = self._require_entity(self.inventory, arguments["sku"])
                self._require_department(item["department"], claims)
            elif tool_name != "create_erp_ticket":
                raise ERPCRMError(400, "Unknown write tool")

    def update_lead_status(self, lead_id: str, new_status: str, reason: str, claims: UserClaims) -> dict:
        with self._lock:
            lead = self._require_entity(self.leads, lead_id)
            self._require_department(lead["owner_department"], claims)
            self._maybe_fail("update_lead_status", claims)
            lead["status"] = new_status
            lead["notes"] = f"{lead['notes']} Status change: {reason}".strip()
            self.audit_log.append({"action": "update_lead_status", "user_id": claims.user_id, "department": claims.department, "lead_id": lead_id, "new_status": new_status, "reason": reason})
            return deepcopy(lead)

    def adjust_inventory_stock(self, sku: str, delta: int, reason: str, claims: UserClaims) -> dict:
        with self._lock:
            item = self._require_entity(self.inventory, sku)
            self._require_department(item["department"], claims)
            self._maybe_fail("adjust_inventory_stock", claims)
            if item["stock_qty"] + delta < 0:
                raise ERPCRMError(409, "Stock quantity cannot become negative")
            item["stock_qty"] += delta
            self.audit_log.append({"action": "adjust_inventory_stock", "user_id": claims.user_id, "department": claims.department, "sku": sku, "delta": delta, "reason": reason})
            result = deepcopy(item)
            result["needs_reorder"] = result["stock_qty"] <= result["reorder_threshold"]
            return result

    def create_erp_ticket(self, priority: str, summary: str, claims: UserClaims) -> dict:
        with self._lock:
            self._maybe_fail("create_erp_ticket", claims)
            prefix = {"Engineering": "ENG", "Finance": "FIN", "Operations": "OPS"}.get(claims.department, "GEN")
            next_number = self._ticket_sequence.get(claims.department, 0) + 1
            self._ticket_sequence[claims.department] = next_number
            ticket = {"ticket_id": f"TICKET-{prefix}-{next_number:03d}", "department": claims.department, "priority": priority, "summary": summary, "status": "open"}
            self.tickets[ticket["ticket_id"]] = ticket
            self.audit_log.append({"action": "create_erp_ticket", "user_id": claims.user_id, "department": claims.department, "ticket_id": ticket["ticket_id"]})
            return deepcopy(ticket)


default_store = MockERPCRMStore()


def reset_state() -> None:
    default_store.reset_state()


def _claims_from_header(authorization: Annotated[str | None, Header()] = None) -> UserClaims:
    try:
        return decode_bearer_token(authorization)
    except AuthenticationError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


def create_router(store: MockERPCRMStore) -> APIRouter:
    """Expose scoped reads; writes are only exposed by the approval endpoint in Phase 4."""
    router = APIRouter(prefix="/v1/mock-erp", tags=["mock-erp"])

    @router.get("/inventory/{sku}")
    def inventory(
        sku: str,
        claims: Annotated[UserClaims, Depends(_claims_from_header)],
        simulate_transient_failures: Annotated[int, Query(ge=0)] = 0,
    ) -> dict:
        try:
            return store.lookup_inventory(sku, claims, simulate_transient_failures)
        except ERPCRMError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    @router.get("/leads/{lead_id}")
    def lead(
        lead_id: str,
        claims: Annotated[UserClaims, Depends(_claims_from_header)],
        simulate_transient_failures: Annotated[int, Query(ge=0)] = 0,
    ) -> dict:
        try:
            return store.get_lead_details(lead_id, claims, simulate_transient_failures)
        except ERPCRMError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    @router.get("/tickets")
    def tickets(
        claims: Annotated[UserClaims, Depends(_claims_from_header)],
        status: str | None = None,
        simulate_transient_failures: Annotated[int, Query(ge=0)] = 0,
    ) -> dict:
        try:
            return store.list_department_tickets(claims, status, simulate_transient_failures)
        except ERPCRMError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    return router


router = create_router(default_store)
