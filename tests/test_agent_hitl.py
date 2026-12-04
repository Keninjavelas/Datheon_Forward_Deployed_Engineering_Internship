"""Offline ERP/CRM scoping, retries, validation, traces, and approval gates."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.agent.mock_erp_crm import ERPCRMError, MockERPCRMStore, create_router
from src.agent.orchestrator import AgentOrchestrator, ApprovalError, PlannedAction
from src.agent.tools import TOOL_SPECS, ToolExecutor
from src.core.config import Settings
from src.core.security import UserClaims, create_dev_token


@pytest.fixture
def agent_stack():
    store = MockERPCRMStore()
    executor = ToolExecutor(store, max_attempts=3, base_delay=0)
    agent = AgentOrchestrator(executor, Settings(_env_file=None, llm_mode="mock"))
    claims = UserClaims(user_id="eng-user", department="Engineering", clearance_tier=2)
    return store, executor, agent, claims


def test_read_tools_return_ordered_thought_action_observation_trace(agent_stack) -> None:
    _, _, agent, claims = agent_stack
    inventory = agent.run_agent("Look up inventory SKU-ENG-001", claims)
    lead = agent.run_agent("Show lead LEAD-ENG-001", claims)
    tickets = agent.run_agent("List open tickets", claims)
    assert [result.status for result in [inventory, lead, tickets]] == ["completed"] * 3
    assert [inventory.steps[0].action, lead.steps[0].action, tickets.steps[0].action] == [
        "lookup_inventory", "get_lead_details", "list_department_tickets"
    ]
    for result in [inventory, lead, tickets]:
        assert [step.step for step in result.steps] == list(range(1, len(result.steps) + 1))
        assert all(step.thought and step.action and step.observation for step in result.steps)
        assert all(isinstance(step.action_input, dict) for step in result.steps)
        assert result.steps[-1].status == "completed"
    assert json.loads(inventory.steps[-1].observation)["stock_qty"] == 12
    assert json.loads(tickets.steps[-1].observation)["tickets"][0]["department"] == "Engineering"
    assert TOOL_SPECS["lookup_inventory"].kind == "read"
    assert TOOL_SPECS["update_lead_status"].kind == "sensitive_write"


def test_two_transient_503_failures_recover_on_third_attempt(agent_stack) -> None:
    store, _, agent, claims = agent_stack
    store.set_transient_failures("lookup_inventory", 2, user_id=claims.user_id)
    result = agent.run_agent("Lookup inventory SKU-ENG-001", claims)
    assert result.status == "completed"
    assert [step.status for step in result.steps] == ["retried", "retried", "completed"]
    assert all("503" in step.observation for step in result.steps[:2])
    assert json.loads(result.steps[-1].observation)["sku"] == "SKU-ENG-001"


def test_validation_observation_and_mock_argument_repair(agent_stack) -> None:
    store, executor, agent, claims = agent_stack
    original = store.get_lead_details("LEAD-ENG-001", claims)
    invalid = agent.run_agent(
        "invalid request",
        claims,
        planned_actions=[PlannedAction("update_lead_status", {
            "lead_id": "LEAD-ENG-001", "new_status": "impossible", "reason": "Customer requested the change"
        }, "Validate the requested lead status.")],
    )
    assert invalid.status == "failed"
    assert invalid.steps[0].status == "error"
    assert json.loads(invalid.steps[0].observation)["error"] == "validation_error"
    assert store.get_lead_details("LEAD-ENG-001", claims) == original
    repaired = agent.run_agent(
        "lookup",
        claims,
        planned_actions=[PlannedAction("lookup_inventory", {"sku": "sku-eng-001"}, "Look up the requested SKU.")],
    )
    assert repaired.status == "completed"
    assert [step.status for step in repaired.steps] == ["error", "completed"]
    assert repaired.steps[-1].action_input["sku"] == "SKU-ENG-001"
    direct_write = executor.execute("update_lead_status", {
        "lead_id": "LEAD-ENG-001", "new_status": "proposal", "reason": "Requested by customer"
    }, claims)
    assert direct_write.error_type == "approval_required"
    assert store.get_lead_details("LEAD-ENG-001", claims) == original


def test_hitl_lead_write_pauses_and_only_owner_can_approve(agent_stack) -> None:
    store, _, agent, claims = agent_stack
    before = store.get_lead_details("LEAD-ENG-001", claims)
    run = agent.run_agent(
        "Get lead LEAD-ENG-001 then update status to qualified because budget was approved",
        claims,
    )
    assert run.status == "awaiting_approval"
    assert [step.action for step in run.steps] == ["get_lead_details", "update_lead_status"]
    assert run.steps[-1].status == "awaiting_approval"
    assert store.get_lead_details("LEAD-ENG-001", claims) == before
    approval_id = run.pending_approval.approval_id
    for outsider in [
        UserClaims(user_id="other-eng-user", department="Engineering", clearance_tier=4),
        UserClaims(user_id="finance-user", department="Finance", clearance_tier=4),
    ]:
        with pytest.raises(ApprovalError) as error:
            agent.resolve_approval(approval_id, outsider, approved=True)
        assert error.value.status_code == 403
        assert store.get_lead_details("LEAD-ENG-001", claims) == before
    completed = agent.resolve_approval(approval_id, claims, approved=True)
    assert completed.status == "completed"
    assert completed.pending_approval.status == "approved"
    assert completed.steps[-1].status == "completed"
    assert completed.steps[-1].step == 3
    assert store.get_lead_details("LEAD-ENG-001", claims)["status"] == "qualified"
    assert store.audit_log[-1]["reason"] == "budget was approved"
    with pytest.raises(ApprovalError) as duplicate:
        agent.resolve_approval(approval_id, claims, approved=True)
    assert duplicate.value.status_code == 409


def test_inventory_rejection_and_ticket_approval(agent_stack) -> None:
    store, _, agent, claims = agent_stack
    before = store.lookup_inventory("SKU-ENG-001", claims)["stock_qty"]
    adjustment = agent.run_agent(
        "Lookup SKU-ENG-001 then adjust stock by -3 because field deployment used kits",
        claims,
    )
    assert adjustment.status == "awaiting_approval"
    assert store.lookup_inventory("SKU-ENG-001", claims)["stock_qty"] == before
    cancelled = agent.resolve_approval(adjustment.pending_approval.approval_id, claims, approved=False)
    assert cancelled.status == "completed" and cancelled.pending_approval.status == "rejected"
    assert store.lookup_inventory("SKU-ENG-001", claims)["stock_qty"] == before
    assert store.audit_log == []
    approved_adjustment = agent.run_agent(
        "Adjust stock SKU-ENG-001 by -3 because field deployment used kits",
        claims,
    )
    assert approved_adjustment.status == "awaiting_approval"
    adjusted = agent.resolve_approval(approved_adjustment.pending_approval.approval_id, claims, approved=True)
    assert adjusted.status == "completed"
    assert store.lookup_inventory("SKU-ENG-001", claims)["stock_qty"] == before - 3
    assert store.audit_log[-1]["reason"] == "field deployment used kits"
    ticket = agent.run_agent("Create critical ticket: Gateway field sync stopped at client site", claims)
    assert ticket.status == "awaiting_approval"
    assert len(store.list_department_tickets(claims)["tickets"]) == 1
    created = agent.resolve_approval(ticket.pending_approval.approval_id, claims, approved=True)
    assert created.status == "completed"
    assert len(store.list_department_tickets(claims)["tickets"]) == 2
    assert json.loads(created.final_answer)["department"] == "Engineering"
    store.reset_state()
    assert store.lookup_inventory("SKU-ENG-001", claims)["stock_qty"] == before
    assert store.audit_log == []


def test_department_scope_and_router_auth(agent_stack) -> None:
    store, _, agent, claims = agent_stack
    finance = UserClaims(user_id="finance-user", department="Finance", clearance_tier=4)
    with pytest.raises(ERPCRMError) as forbidden:
        store.lookup_inventory("SKU-ENG-001", finance)
    assert forbidden.value.status_code == 403
    with pytest.raises(ERPCRMError) as forbidden_write:
        store.check_write_access("adjust_inventory_stock", {"sku": "SKU-FIN-001"}, claims)
    assert forbidden_write.value.status_code == 403
    cross_department = agent.run_agent(
        "Update lead LEAD-FIN-001 status to proposal because customer requested a revision",
        claims,
    )
    assert cross_department.status == "failed"
    assert cross_department.pending_approval is None
    assert store.get_lead_details("LEAD-FIN-001", finance)["status"] == "qualified"
    app = FastAPI()
    app.include_router(create_router(store))
    client = TestClient(app)
    url = "/v1/mock-erp/inventory/SKU-ENG-001"
    assert client.get(url).status_code == 401
    finance_header = {"Authorization": f"Bearer {create_dev_token(finance.user_id, finance.department, finance.clearance_tier)}"}
    assert client.get(url, headers=finance_header).status_code == 403
    eng_header = {"Authorization": f"Bearer {create_dev_token(claims.user_id, claims.department, claims.clearance_tier)}"}
    assert client.get(url, headers=eng_header).json()["sku"] == "SKU-ENG-001"
    assert client.post("/v1/mock-erp/tickets", headers=eng_header, json={"summary": "bypass"}).status_code == 405
    fault_url = url + "?simulate_transient_failures=2"
    assert [client.get(fault_url, headers=eng_header).status_code for _ in range(3)] == [503, 503, 200]


def test_openai_compatible_tool_call_path_uses_validation_and_trace(agent_stack) -> None:
    store, executor, _, claims = agent_stack
    tool_call = SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(name="lookup_inventory", arguments='{"sku":"SKU-ENG-001"}'),
    )
    replies = iter([
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[tool_call]))], usage=None),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Inventory checked.", tool_calls=[]))], usage=None),
    ])
    seen_messages = []

    def fake_create(**kwargs):
        seen_messages.append(kwargs["messages"])
        return next(replies)

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    agent = AgentOrchestrator(
        executor,
        Settings(_env_file=None, llm_mode="openai", openai_api_key="dummy"),
        llm_client=fake_client,
    )
    run = agent.run_agent("Check inventory SKU-ENG-001", claims)
    assert run.status == "completed" and run.final_answer == "Inventory checked."
    assert run.steps[0].action == "lookup_inventory"
    assert seen_messages[1][-1]["role"] == "tool"
    assert json.loads(seen_messages[1][-1]["content"])["stock_qty"] == 12


def test_openai_tool_call_still_pauses_before_write(agent_stack) -> None:
    store, executor, _, claims = agent_stack
    before = store.get_lead_details("LEAD-ENG-001", claims)
    tool_call = SimpleNamespace(
        id="call-write",
        function=SimpleNamespace(
            name="update_lead_status",
            arguments=json.dumps({"lead_id": "LEAD-ENG-001", "new_status": "proposal", "reason": "Customer requested proposal"}),
        ),
    )
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[tool_call]))], usage=None)
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: response)))
    agent = AgentOrchestrator(
        executor,
        Settings(_env_file=None, llm_mode="openai", openai_api_key="dummy"),
        llm_client=fake_client,
    )
    run = agent.run_agent("Move the lead to proposal", claims)
    assert run.status == "awaiting_approval"
    assert run.steps[-1].status == "awaiting_approval"
    assert store.get_lead_details("LEAD-ENG-001", claims) == before


def test_sqlite_approval_and_erp_state_survive_restart(tmp_path: Path) -> None:
    db_path = str(tmp_path / "state.db")
    claims = UserClaims(user_id="eng-user", department="Engineering", clearance_tier=2)
    first_store = MockERPCRMStore(db_path)
    assert first_store.journal_mode() == "wal"
    first_agent = AgentOrchestrator(ToolExecutor(first_store, base_delay=0), Settings(_env_file=None, llm_mode="mock"))
    pending = first_agent.run_agent(
        "Update lead LEAD-ENG-001 status to qualified because budget was approved",
        claims,
    )
    approval_id = pending.pending_approval.approval_id
    assert first_store.get_lead_details("LEAD-ENG-001", claims)["status"] == "new"
    first_store.close()
    second_store = MockERPCRMStore(db_path)
    second_agent = AgentOrchestrator(ToolExecutor(second_store, base_delay=0), Settings(_env_file=None, llm_mode="mock"))
    resolved = second_agent.resolve_approval(approval_id, claims, approved=True)
    assert resolved.status == "completed"
    assert second_store.get_lead_details("LEAD-ENG-001", claims)["status"] == "qualified"
    second_store.close()
    third_store = MockERPCRMStore(db_path)
    assert third_store.get_lead_details("LEAD-ENG-001", claims)["status"] == "qualified"
    third_agent = AgentOrchestrator(ToolExecutor(third_store, base_delay=0), Settings(_env_file=None, llm_mode="mock"))
    with pytest.raises(ApprovalError) as duplicate:
        third_agent.resolve_approval(approval_id, claims, approved=True)
    assert duplicate.value.status_code == 409
    third_store.close()
