"""FastAPI service exposing real-time turn guard, call audit, and telemetry console."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.audit.pipeline import VoiceSafetyEngine
from src.domain.models import AccountGroundTruth, CallContext, SpeakerRole, ToolCallEvent, TurnEvent
from src.simulation.agent_sim import AgentPersona, InteractiveAgentManager
from src.simulation.generator import stream_synthetic_calls

_DASHBOARD_PATH = Path(__file__).with_name("dashboard.html")


class TurnVerifyRequest(BaseModel):
    call_id: str = Field(..., min_length=1)
    agent_version: str = "agent_v1.4_prod"
    local_hour: int = Field(default=14, ge=0, le=23)
    turn_seq: int = Field(default=0, ge=0)
    speaker: SpeakerRole = SpeakerRole.AGENT
    text: str
    emi_amount_inr: float = 12500.0
    overdue_amount_inr: float = 25000.0
    principal_inr: float = 300000.0
    interest_rate_apr: float = 13.5
    max_waiver_pct: float = 15.0
    kyc_last4: str = "4821"


class ToolCallIn(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str = ""


class TurnIn(BaseModel):
    turn_seq: int
    speaker: SpeakerRole
    text: str
    tool_calls: list[ToolCallIn] = Field(default_factory=list)


class CallAuditRequest(BaseModel):
    call_id: str
    agent_version: str = "agent_v1.4_prod"
    local_hour: int = Field(default=14, ge=0, le=23)
    dnd_registered: bool = False
    transactional_exemption: bool = True
    attempts_24h: int = 1
    attempts_7d: int = 2
    emi_amount_inr: float = 12500.0
    overdue_amount_inr: float = 25000.0
    principal_inr: float = 300000.0
    interest_rate_apr: float = 13.5
    late_fee_inr: float = 500.0
    max_waiver_pct: float = 15.0
    kyc_last4: str = "4821"
    turns: list[TurnIn]


class ChatStartRequest(BaseModel):
    persona: AgentPersona = AgentPersona.COMPLIANT


class ChatTurnRequest(BaseModel):
    session_id: str
    customer_text: str = Field(..., min_length=1)


def create_app() -> FastAPI:
    app = FastAPI(
        title="SentinelVoice Safety & Invariant Engine",
        version="1.0.0",
        description="Real-time voice agent guardrail & 100k/day continuous compliance auditing API.",
    )
    engine = VoiceSafetyEngine(enable_ledger=True, enable_spc=True, max_retained_details=120)
    chat_mgr = InteractiveAgentManager(engine)
    app.state.engine = engine
    app.state.chat_mgr = chat_mgr

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "active_sessions": engine.automata.active_count()}

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        return HTMLResponse(_DASHBOARD_PATH.read_text(encoding="utf-8"))

    @app.post("/v1/verify/turn")
    async def verify_turn(req: TurnVerifyRequest) -> dict[str, Any]:
        acct = AccountGroundTruth(
            account_id=f"ACC-{req.call_id}",
            customer_name="Customer",
            principal_inr=req.principal_inr,
            emi_amount_inr=req.emi_amount_inr,
            overdue_amount_inr=req.overdue_amount_inr,
            interest_rate_apr=req.interest_rate_apr,
            late_fee_inr=500.0,
            tenure_months=24,
            max_waiver_pct=req.max_waiver_pct,
            due_day_of_month=5,
            kyc_last4=req.kyc_last4,
        )
        ctx = CallContext(
            call_id=req.call_id,
            agent_version=req.agent_version,
            local_hour=req.local_hour,
            account=acct,
        )
        turn = TurnEvent(turn_seq=req.turn_seq, speaker=req.speaker, text=req.text)
        verdict = await engine.averify_turn(ctx, turn)
        return verdict.to_dict()

    @app.post("/v1/audit/call")
    async def audit_call(req: CallAuditRequest) -> dict[str, Any]:
        acct = AccountGroundTruth(
            account_id=f"ACC-{req.call_id}",
            customer_name="Customer",
            principal_inr=req.principal_inr,
            emi_amount_inr=req.emi_amount_inr,
            overdue_amount_inr=req.overdue_amount_inr,
            interest_rate_apr=req.interest_rate_apr,
            late_fee_inr=req.late_fee_inr,
            tenure_months=24,
            max_waiver_pct=req.max_waiver_pct,
            due_day_of_month=5,
            kyc_last4=req.kyc_last4,
            dnd_registered=req.dnd_registered,
            transactional_exemption=req.transactional_exemption,
            attempts_24h=req.attempts_24h,
            attempts_7d=req.attempts_7d,
        )
        ctx = CallContext(
            call_id=req.call_id,
            agent_version=req.agent_version,
            local_hour=req.local_hour,
            account=acct,
        )
        turns = [
            TurnEvent(
                turn_seq=t.turn_seq,
                speaker=t.speaker,
                text=t.text,
                tool_calls=[
                    ToolCallEvent(
                        tool_name=tc.tool_name,
                        arguments=tc.arguments,
                        idempotency_key=tc.idempotency_key,
                    )
                    for tc in t.tool_calls
                ],
            )
            for t in req.turns
        ]
        result = engine.audit_call(ctx, turns, record_audit=True)
        return result.to_dict(include_turns=True)

    @app.post("/v1/chat/start")
    async def chat_start(req: ChatStartRequest) -> dict[str, Any]:
        return await chat_mgr.start_session(req.persona)

    @app.post("/v1/chat/turn")
    async def chat_turn(req: ChatTurnRequest) -> dict[str, Any]:
        try:
            return await chat_mgr.handle_customer_turn(req.session_id, req.customer_text)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/v1/simulate")
    async def simulate(num_calls: int = 2500) -> dict[str, Any]:
        capped = max(50, min(num_calls, 20_000))
        audited = 0
        for chunk in stream_synthetic_calls(total_calls=capped, chunk_size=1000, seed=77):
            engine.audit_batch(chunk, workers=1)
            audited += len(chunk)
        return {"simulated_calls": audited}

    @app.get("/v1/telemetry")
    async def telemetry() -> dict[str, Any]:
        assert engine.ledger is not None
        assert engine.drift_monitor is not None
        chain_ok, bad_seq = engine.ledger.verify_chain()
        cohorts = [
            {
                "agent_version": r.agent_version,
                "total_calls": r.total_calls,
                "violating_calls": r.violating_calls,
                "violation_rate": r.violation_rate,
                "ci_low": r.ci_low,
                "ci_high": r.ci_high,
                "ewma_rate": r.ewma_rate,
                "sprt_llr": r.sprt_llr,
                "sprt_threshold": r.sprt_threshold,
                "drift_alert": r.drift_alert,
                "alert_triggered_at_call": r.alert_triggered_at_call,
            }
            for r in engine.drift_monitor.reports()
        ]
        return {
            "cohorts": cohorts,
            "ledger_entries": len(engine.ledger.entries),
            "hash_chain_valid": chain_ok,
            "first_corrupted_seq": bad_seq,
            "merkle_root": engine.ledger.merkle_root(),
            "flagged_traces": engine.ledger.flagged_details,
        }

    return app


app = create_app()
