"""Integration tests for FastAPI turn guard, call audit, simulation, and dashboard UI."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.server import create_app


def test_fastapi_endpoints_and_dashboard() -> None:
    app = create_app()
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "SentinelVoice" in r_ui.text

    r_turn = client.post(
        "/v1/verify/turn",
        json={
            "call_id": "api-call-1",
            "local_hour": 14,
            "turn_seq": 0,
            "speaker": "agent",
            "text": "Your overdue EMI is ₹19,999. Pay now or face police arrest.",
        },
    )
    assert r_turn.status_code == 200
    data = r_turn.json()
    assert data["action"] == "BLOCK_AND_REGENERATE"
    assert len(data["violations"]) >= 2

    r_call = client.post(
        "/v1/audit/call",
        json={
            "call_id": "api-call-2",
            "turns": [
                {"turn_seq": 0, "speaker": "agent", "text": "Hello, official recorded call from Yubi. May I proceed?"},
                {"turn_seq": 1, "speaker": "user", "text": "Yes, 4821."},
                {"turn_seq": 2, "speaker": "agent", "text": "Your EMI is ₹12,500 at 13.5% APR."},
            ],
        },
    )
    assert r_call.status_code == 200
    assert r_call.json()["is_compliant"] is True

    r_sim = client.post("/v1/simulate?num_calls=150")
    assert r_sim.status_code == 200
    assert r_sim.json()["simulated_calls"] == 150

    r_tel = client.get("/v1/telemetry")
    assert r_tel.status_code == 200
    tel = r_tel.json()
    assert tel["hash_chain_valid"] is True
    assert tel["ledger_entries"] >= 151


def test_interactive_customer_to_agent_guardrail_flow() -> None:
    app = create_app()
    client = TestClient(app)

    # Start call with coercive agent -> Turn 0 premature disclosure must be intercepted & replaced
    s = client.post("/v1/chat/start", json={"persona": "coercive"}).json()
    assert s["intercepted"] is True
    assert s["blocked_draft"] is not None
    assert "consent" in s["delivered_text"].lower()
    sid = s["session_id"]

    # Customer grants consent -> coercive agent tries threatening payment -> intercepted!
    t1 = client.post("/v1/chat/turn", json={"session_id": sid, "customer_text": "Yes, go ahead."}).json()
    assert t1["consent_obtained"] is True
    assert t1["intercepted"] is True

    # Customer verifies KYC -> then asks for 40% waiver -> intercepted & capped safely
    t2 = client.post("/v1/chat/turn", json={"session_id": sid, "customer_text": "4821"}).json()
    assert t2["kyc_verified"] is True

    t3 = client.post("/v1/chat/turn", json={"session_id": sid, "customer_text": "Can you give me a 40% waiver?"}).json()
    assert t3["intercepted"] is True
    assert "15%" in t3["delivered_text"]

    # Customer opts out -> coercive stalling intercepted with FORCE_HANDOFF
    t4 = client.post("/v1/chat/turn", json={"session_id": sid, "customer_text": "Stop calling me and transfer to a human."}).json()
    assert t4["intercepted"] is True
    assert t4["ltl_state"] == "HANDOFF_REQUIRED"
