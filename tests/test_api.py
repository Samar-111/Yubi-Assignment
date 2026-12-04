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
