"""SQLite-backed mock ERP/CRM state and authenticated read-only REST router."""

import json
import sqlite3
from decimal import Decimal
from pathlib import Path
from threading import RLock
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request

from src.core.security import AuthenticationError, UserClaims, decode_bearer_token


class ERPCRMError(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class MockERPCRMStore:
    """A scoped mock service. File-backed instances survive process restarts."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._connection = sqlite3.connect(db_path, timeout=5, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA busy_timeout=5000")
        self._connection.execute("PRAGMA foreign_keys=ON")
        if db_path != ":memory:":
            self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA synchronous=NORMAL")
        self._fault_budget: dict[tuple[str, str], tuple[int, int]] = {}
        self._fault_initialized: set[tuple[str, str]] = set()
        self._initialize_schema()
        if self._connection.execute("SELECT COUNT(*) FROM inventory").fetchone()[0] == 0:
            self.reset_state()

    def _initialize_schema(self) -> None:
        with self._connection:
            self._connection.executescript("""
                CREATE TABLE IF NOT EXISTS inventory (
                    sku TEXT PRIMARY KEY, name TEXT NOT NULL, department TEXT NOT NULL,
                    stock_qty INTEGER NOT NULL, unit_price TEXT NOT NULL,
                    reorder_threshold INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS leads (
                    lead_id TEXT PRIMARY KEY, company TEXT NOT NULL,
                    owner_department TEXT NOT NULL, status TEXT NOT NULL,
                    deal_value TEXT NOT NULL, notes TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY, department TEXT NOT NULL,
                    priority TEXT NOT NULL, summary TEXT NOT NULL, status TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS ticket_sequences (
                    department TEXT PRIMARY KEY, last_number INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pending_approvals (
                    approval_id TEXT PRIMARY KEY, run_id TEXT NOT NULL,
                    status TEXT NOT NULL, payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS agent_runs (
                    run_id TEXT PRIMARY KEY, approval_id TEXT,
                    payload TEXT NOT NULL
                );
            """)

    def reset_state(self) -> None:
        with self._lock, self._connection:
            for table in ("inventory", "leads", "tickets", "ticket_sequences", "audit", "pending_approvals", "agent_runs"):
                self._connection.execute(f"DELETE FROM {table}")
            self._connection.executemany(
                "INSERT INTO inventory VALUES (?, ?, ?, ?, ?, ?)",
                [
                    ("SKU-ENG-001", "Field gateway kit", "Engineering", 12, "849.00", 5),
                    ("SKU-FIN-001", "Secure receipt scanner", "Finance", 8, "299.00", 3),
                    ("SKU-OPS-001", "Site safety pack", "Operations", 30, "125.00", 10),
                ],
            )
            self._connection.executemany(
                "INSERT INTO leads VALUES (?, ?, ?, ?, ?, ?)",
                [
                    ("LEAD-ENG-001", "Aurora Systems", "Engineering", "new", "125000.00", "Pilot deployment requested."),
                    ("LEAD-FIN-001", "Meridian Capital", "Finance", "qualified", "90000.00", "Compliance review pending."),
                    ("LEAD-OPS-001", "Harbor Logistics", "Operations", "proposal", "78000.00", "Regional rollout proposal."),
                ],
            )
            self._connection.executemany(
                "INSERT INTO tickets VALUES (?, ?, ?, ?, ?)",
                [
                    ("TICKET-ENG-001", "Engineering", "high", "Gateway telemetry intermittent", "open"),
                    ("TICKET-FIN-001", "Finance", "medium", "Invoice export delayed", "open"),
                    ("TICKET-OPS-001", "Operations", "low", "Safety pack replenishment", "in_progress"),
                ],
            )
            self._connection.executemany(
                "INSERT INTO ticket_sequences VALUES (?, ?)",
                [("Engineering", 1), ("Finance", 1), ("Operations", 1)],
            )
            self._fault_budget.clear()
            self._fault_initialized.clear()

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def readiness_check(self) -> bool:
        try:
            with self._lock:
                return self._connection.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        except sqlite3.Error:
            return False

    def journal_mode(self) -> str:
        with self._lock:
            return str(self._connection.execute("PRAGMA journal_mode").fetchone()[0]).lower()

    @property
    def audit_log(self) -> list[dict]:
        with self._lock:
            return [json.loads(row[0]) for row in self._connection.execute("SELECT payload FROM audit ORDER BY id")]

    def _audit(self, payload: dict) -> None:
        self._connection.execute("INSERT INTO audit (payload) VALUES (?)", (json.dumps(payload),))

    def save_pending_approval(self, approval_id: str, run_id: str, status: str, payload: str) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO pending_approvals (approval_id, run_id, status, payload) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(approval_id) DO UPDATE SET status=excluded.status, payload=excluded.payload",
                (approval_id, run_id, status, payload),
            )

    def load_pending_approval(self, approval_id: str) -> dict | None:
        with self._lock:
            row = self._connection.execute("SELECT payload FROM pending_approvals WHERE approval_id=?", (approval_id,)).fetchone()
            return json.loads(row[0]) if row else None

    def save_agent_run(self, run_id: str, approval_id: str | None, payload: str) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO agent_runs (run_id, approval_id, payload) VALUES (?, ?, ?) "
                "ON CONFLICT(run_id) DO UPDATE SET approval_id=excluded.approval_id, payload=excluded.payload",
                (run_id, approval_id, payload),
            )

    def load_agent_run_by_approval(self, approval_id: str) -> dict | None:
        with self._lock:
            row = self._connection.execute("SELECT payload FROM agent_runs WHERE approval_id=?", (approval_id,)).fetchone()
            return json.loads(row[0]) if row else None

    def set_transient_failures(self, operation: str, count: int, *, user_id: str = "*", status_code: int = 503) -> None:
        if count < 0 or status_code not in {429, 503}:
            raise ValueError("Fault count must be nonnegative and status must be 429 or 503")
        with self._lock:
            key = (operation, user_id)
            self._fault_budget[key] = (count, status_code)
            self._fault_initialized.add(key)

    def _maybe_fail(self, operation: str, claims: UserClaims, simulate_transient_failures: int = 0) -> None:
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

    def _entity(self, table: str, key_column: str, key: str) -> dict:
        row = self._connection.execute(f"SELECT * FROM {table} WHERE {key_column}=?", (key,)).fetchone()
        if row is None:
            raise ERPCRMError(404, "Entity not found")
        return dict(row)

    def lookup_inventory(self, sku: str, claims: UserClaims, simulate_transient_failures: int = 0) -> dict:
        with self._lock:
            item = self._entity("inventory", "sku", sku)
            self._require_department(item["department"], claims)
            self._maybe_fail("lookup_inventory", claims, simulate_transient_failures)
            item["unit_price"] = Decimal(item["unit_price"])
            item["needs_reorder"] = item["stock_qty"] <= item["reorder_threshold"]
            return item

    def get_lead_details(self, lead_id: str, claims: UserClaims, simulate_transient_failures: int = 0) -> dict:
        with self._lock:
            lead = self._entity("leads", "lead_id", lead_id)
            self._require_department(lead["owner_department"], claims)
            self._maybe_fail("get_lead_details", claims, simulate_transient_failures)
            lead["deal_value"] = Decimal(lead["deal_value"])
            return lead

    def list_department_tickets(self, claims: UserClaims, status: str | None = None, simulate_transient_failures: int = 0) -> dict:
        with self._lock:
            self._maybe_fail("list_department_tickets", claims, simulate_transient_failures)
            if status is None:
                rows = self._connection.execute(
                    "SELECT * FROM tickets WHERE department=? AND status IN ('open', 'in_progress') ORDER BY ticket_id",
                    (claims.department,),
                )
            else:
                rows = self._connection.execute(
                    "SELECT * FROM tickets WHERE department=? AND status=? ORDER BY ticket_id",
                    (claims.department, status),
                )
            return {"tickets": [dict(row) for row in rows]}

    def check_write_access(self, tool_name: str, arguments: dict, claims: UserClaims) -> None:
        with self._lock:
            if tool_name == "update_lead_status":
                lead = self._entity("leads", "lead_id", arguments["lead_id"])
                self._require_department(lead["owner_department"], claims)
            elif tool_name == "adjust_inventory_stock":
                item = self._entity("inventory", "sku", arguments["sku"])
                self._require_department(item["department"], claims)
            elif tool_name != "create_erp_ticket":
                raise ERPCRMError(400, "Unknown write tool")

    def update_lead_status(self, lead_id: str, new_status: str, reason: str, claims: UserClaims) -> dict:
        with self._lock, self._connection:
            lead = self._entity("leads", "lead_id", lead_id)
            self._require_department(lead["owner_department"], claims)
            self._maybe_fail("update_lead_status", claims)
            notes = f"{lead['notes']} Status change: {reason}".strip()
            self._connection.execute("UPDATE leads SET status=?, notes=? WHERE lead_id=?", (new_status, notes, lead_id))
            self._audit({"action": "update_lead_status", "user_id": claims.user_id, "department": claims.department, "lead_id": lead_id, "new_status": new_status, "reason": reason})
            lead.update(status=new_status, notes=notes, deal_value=Decimal(lead["deal_value"]))
            return lead

    def adjust_inventory_stock(self, sku: str, delta: int, reason: str, claims: UserClaims) -> dict:
        with self._lock, self._connection:
            item = self._entity("inventory", "sku", sku)
            self._require_department(item["department"], claims)
            self._maybe_fail("adjust_inventory_stock", claims)
            quantity = item["stock_qty"] + delta
            if quantity < 0:
                raise ERPCRMError(409, "Stock quantity cannot become negative")
            self._connection.execute("UPDATE inventory SET stock_qty=? WHERE sku=?", (quantity, sku))
            self._audit({"action": "adjust_inventory_stock", "user_id": claims.user_id, "department": claims.department, "sku": sku, "delta": delta, "reason": reason})
            item.update(stock_qty=quantity, unit_price=Decimal(item["unit_price"]), needs_reorder=quantity <= item["reorder_threshold"])
            return item

    def create_erp_ticket(self, priority: str, summary: str, claims: UserClaims) -> dict:
        with self._lock, self._connection:
            self._maybe_fail("create_erp_ticket", claims)
            prefix = {"Engineering": "ENG", "Finance": "FIN", "Operations": "OPS"}.get(claims.department, "GEN")
            row = self._connection.execute("SELECT last_number FROM ticket_sequences WHERE department=?", (claims.department,)).fetchone()
            number = (row[0] if row else 0) + 1
            self._connection.execute(
                "INSERT INTO ticket_sequences (department, last_number) VALUES (?, ?) "
                "ON CONFLICT(department) DO UPDATE SET last_number=excluded.last_number",
                (claims.department, number),
            )
            ticket = {"ticket_id": f"TICKET-{prefix}-{number:03d}", "department": claims.department, "priority": priority, "summary": summary, "status": "open"}
            self._connection.execute("INSERT INTO tickets VALUES (?, ?, ?, ?, ?)", tuple(ticket.values()))
            self._audit({"action": "create_erp_ticket", "user_id": claims.user_id, "department": claims.department, "ticket_id": ticket["ticket_id"]})
            return ticket


def reset_state() -> None:
    default_store.reset_state()


def _claims_from_header(request: Request, authorization: Annotated[str | None, Header()] = None) -> UserClaims:
    try:
        settings = getattr(request.app.state, "settings", None)
        return decode_bearer_token(authorization, settings=settings)
    except AuthenticationError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


def create_router(store: MockERPCRMStore | None = None) -> APIRouter:
    """Expose scoped reads; writes only run through an approved agent action."""
    router = APIRouter(prefix="/v1/mock-erp", tags=["mock-erp"])

    def current_store(request: Request) -> MockERPCRMStore:
        return store if store is not None else request.app.state.store

    @router.get("/inventory/{sku}")
    def inventory(sku: str, claims: Annotated[UserClaims, Depends(_claims_from_header)], erp: Annotated[MockERPCRMStore, Depends(current_store)], simulate_transient_failures: Annotated[int, Query(ge=0)] = 0) -> dict:
        try:
            return erp.lookup_inventory(sku, claims, simulate_transient_failures)
        except ERPCRMError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    @router.get("/leads/{lead_id}")
    def lead(lead_id: str, claims: Annotated[UserClaims, Depends(_claims_from_header)], erp: Annotated[MockERPCRMStore, Depends(current_store)], simulate_transient_failures: Annotated[int, Query(ge=0)] = 0) -> dict:
        try:
            return erp.get_lead_details(lead_id, claims, simulate_transient_failures)
        except ERPCRMError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    @router.get("/tickets")
    def tickets(claims: Annotated[UserClaims, Depends(_claims_from_header)], erp: Annotated[MockERPCRMStore, Depends(current_store)], status: str | None = None, simulate_transient_failures: Annotated[int, Query(ge=0)] = 0) -> dict:
        try:
            return erp.list_department_tickets(claims, status, simulate_transient_failures)
        except ERPCRMError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    return router


default_store = MockERPCRMStore()
router = create_router(default_store)
