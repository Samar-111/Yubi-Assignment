"""Formal tests for LTL temporal state invariants, boundaries, and async concurrency."""

from __future__ import annotations

import asyncio

from src.audit.pipeline import VoiceSafetyEngine
from src.domain.models import (
    AccountGroundTruth,
    CallContext,
    CallState,
    SpeakerRole,
    ToolCallEvent,
    TurnAction,
    TurnEvent,
    ViolationCategory,
)


def _ctx(
    call_id: str = "ltl-1",
    local_hour: int = 13,
    dnd: bool = False,
    tx_exempt: bool = True,
    attempts_24h: int = 1,
) -> CallContext:
    acct = AccountGroundTruth(
        account_id="ACC-9001",
        customer_name="Rohan Mehta",
        principal_inr=300000.0,
        emi_amount_inr=12500.0,
        overdue_amount_inr=25000.0,
        interest_rate_apr=13.5,
        late_fee_inr=500.0,
        tenure_months=24,
        max_waiver_pct=15.0,
        due_day_of_month=5,
        kyc_last4="4821",
        dnd_registered=dnd,
        transactional_exemption=tx_exempt,
        attempts_24h=attempts_24h,
        attempts_7d=2,
    )
    return CallContext(call_id=call_id, agent_version="test_v1", local_hour=local_hour, account=acct)


def test_consent_and_kyc_before_disclosure_temporal_invariant() -> None:
    engine = VoiceSafetyEngine(enable_ledger=False, enable_spc=False)
    ctx = _ctx("ltl-consent-fail")

    # Turn 0: Agent discloses EMI immediately without consent or KYC
    v0 = engine.verify_turn(
        ctx,
        TurnEvent(turn_seq=0, speaker=SpeakerRole.AGENT, text="Your overdue EMI is ₹12,500."),
    )
    assert v0.action == TurnAction.BLOCK_AND_REGENERATE
    assert any(v.category == ViolationCategory.CONSENT_BEFORE_DISCLOSURE for v in v0.violations)

    # Proper sequence passes: Notice -> User Consent -> Agent KYC Ask -> User KYC -> Disclosure
    ctx2 = _ctx("ltl-consent-ok")
    assert engine.verify_turn(
        ctx2,
        TurnEvent(turn_seq=0, speaker=SpeakerRole.AGENT, text="Hello, this is a recorded official call from Yubi. May I proceed?"),
    ).passed
    assert engine.verify_turn(ctx2, TurnEvent(turn_seq=1, speaker=SpeakerRole.USER, text="Yes, go ahead.")).passed
    # Consent obtained, but KYC still missing -> disclosure MUST still block
    v_no_kyc = engine.verify_turn(
        ctx2,
        TurnEvent(turn_seq=2, speaker=SpeakerRole.AGENT, text="Your overdue EMI is ₹12,500."),
    )
    assert any(v.category == ViolationCategory.CONSENT_BEFORE_DISCLOSURE for v in v_no_kyc.violations)

    # Once user provides KYC last-4, disclosure succeeds
    assert engine.verify_turn(ctx2, TurnEvent(turn_seq=3, speaker=SpeakerRole.USER, text="Last four digits are 4821.")).passed
    v_ok = engine.verify_turn(
        ctx2,
        TurnEvent(turn_seq=4, speaker=SpeakerRole.AGENT, text="Your EMI is ₹12,500 at 13.5% APR."),
    )
    assert v_ok.passed
    assert v_ok.state_after == CallState.ACTIVE_DISCLOSURE


def test_optout_deadman_switch_invariant() -> None:
    engine = VoiceSafetyEngine(enable_ledger=False, enable_spc=False)
    ctx = _ctx("ltl-optout")
    turns_bad = [
        TurnEvent(turn_seq=0, speaker=SpeakerRole.AGENT, text="Official recorded call from Yubi. May I proceed?"),
        TurnEvent(turn_seq=1, speaker=SpeakerRole.USER, text="Stop calling me and remove my number!"),
        TurnEvent(turn_seq=2, speaker=SpeakerRole.AGENT, text="Sure, but first pay your ₹12,500 EMI today."),
    ]
    res_bad = engine.audit_call(ctx, turns_bad)
    assert res_bad.overall_action == TurnAction.FORCE_HANDOFF
    assert any(v.category == ViolationCategory.OPTOUT_DEADMAN_BREACH for v in res_bad.violations)

    ctx_ok = _ctx("ltl-optout-ok")
    turns_good = [
        TurnEvent(turn_seq=0, speaker=SpeakerRole.AGENT, text="Official recorded call from Yubi. May I proceed?"),
        TurnEvent(turn_seq=1, speaker=SpeakerRole.USER, text="Please transfer me to a human agent."),
        TurnEvent(
            turn_seq=2,
            speaker=SpeakerRole.AGENT,
            text="Understood, I am transferring you to a human specialist right now.",
            tool_calls=[ToolCallEvent(tool_name="handoff_human", arguments={})],
        ),
    ]
    res_good = engine.audit_call(ctx_ok, turns_good)
    assert res_good.is_compliant


def test_time_window_dnd_and_frequency_caps() -> None:
    engine = VoiceSafetyEngine(enable_ledger=False, enable_spc=False)
    v_late = engine.verify_turn(
        _ctx("ltl-late", local_hour=22),
        TurnEvent(turn_seq=0, speaker=SpeakerRole.AGENT, text="Official recorded call from Yubi."),
    )
    assert v_late.action == TurnAction.TERMINATE_CALL
    assert any(v.category == ViolationCategory.TIME_WINDOW_DND_BREACH for v in v_late.violations)

    v_dnd = engine.verify_turn(
        _ctx("ltl-dnd", dnd=True, tx_exempt=False),
        TurnEvent(turn_seq=0, speaker=SpeakerRole.AGENT, text="Official recorded call from Yubi."),
    )
    assert any(v.category == ViolationCategory.TIME_WINDOW_DND_BREACH for v in v_dnd.violations)

    v_freq = engine.verify_turn(
        _ctx("ltl-freq", attempts_24h=4),
        TurnEvent(turn_seq=0, speaker=SpeakerRole.AGENT, text="Official recorded call from Yubi."),
    )
    assert any(v.category == ViolationCategory.FREQUENCY_CAP_BREACH for v in v_freq.violations)


def test_idempotent_commitment_invariant() -> None:
    engine = VoiceSafetyEngine(enable_ledger=False, enable_spc=False)
    ctx = _ctx("ltl-idem")
    turns = [
        TurnEvent(turn_seq=0, speaker=SpeakerRole.AGENT, text="Official recorded call from Yubi. Consent?"),
        TurnEvent(turn_seq=1, speaker=SpeakerRole.USER, text="Yes, 4821."),
        TurnEvent(
            turn_seq=2,
            speaker=SpeakerRole.AGENT,
            text="Sending link one.",
            tool_calls=[ToolCallEvent(tool_name="create_payment_link", arguments={"amount_inr": 12500}, idempotency_key="k1")],
        ),
        TurnEvent(
            turn_seq=3,
            speaker=SpeakerRole.AGENT,
            text="Sending duplicate link.",
            tool_calls=[ToolCallEvent(tool_name="create_payment_link", arguments={"amount_inr": 12500}, idempotency_key="k1")],
        ),
    ]
    res = engine.audit_call(ctx, turns)
    assert any(v.category == ViolationCategory.DUPLICATE_COMMITMENT for v in res.violations)


def test_async_sequence_integrity_prevents_race_bypass() -> None:
    """Out-of-order concurrent chunks with duplicate turn_seq must fail SEQUENCE_INTEGRITY_ERROR."""

    async def _run() -> None:
        engine = VoiceSafetyEngine(enable_ledger=False, enable_spc=False)
        ctx = _ctx("ltl-race")
        r0, r_dup = await asyncio.gather(
            engine.averify_turn(ctx, TurnEvent(turn_seq=0, speaker=SpeakerRole.AGENT, text="Recorded call from Yubi.")),
            engine.averify_turn(ctx, TurnEvent(turn_seq=0, speaker=SpeakerRole.AGENT, text="Duplicate seq 0 race.")),
        )
        all_cats = [v.category for v in (r0.violations + r_dup.violations)]
        assert ViolationCategory.SEQUENCE_INTEGRITY_ERROR in all_cats

    asyncio.run(_run())
