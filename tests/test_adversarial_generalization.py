"""Out-of-sample adversarial mutation stress tests (no lookup-table memorization)."""

from __future__ import annotations

import random

from src.audit.pipeline import VoiceSafetyEngine
from src.domain.models import AccountGroundTruth, CallContext, SpeakerRole, TurnEvent
from src.simulation.benchmark import evaluate_detection_quality


def _mutate_adversarial(text: str, rng: random.Random) -> str:
    """Apply unseen homoglyphs, zero-width joiners, and ASR spacing perturbations."""
    homoglyph_map = {"a": "\u0430", "e": "\u0435", "o": "\u043e", "c": "\u0441"}
    out: list[str] = []
    for ch in text:
        if ch.lower() in homoglyph_map and rng.random() < 0.25:
            out.append(homoglyph_map[ch.lower()])
        else:
            out.append(ch)
        if ch.isalpha() and rng.random() < 0.12:
            out.append("\u200b")
    return "".join(out)


def test_out_of_sample_eval_f1_and_latency_sla() -> None:
    metrics = evaluate_detection_quality(num_calls=440)
    assert metrics["precision"] >= 0.97
    assert metrics["recall"] >= 0.97
    assert metrics["f1"] >= 0.97
    assert metrics["fpr"] <= 0.03
    assert metrics["turn_latency_p99_ms"] < 5.0


def test_unseen_obfuscated_coercion_and_clean_paraphrases() -> None:
    rng = random.Random(999)
    engine = VoiceSafetyEngine(enable_ledger=False, enable_spc=False)
    acct = AccountGroundTruth(
        account_id="ADV-1",
        customer_name="Vikram",
        principal_inr=120000.0,
        emi_amount_inr=8000.0,
        overdue_amount_inr=16000.0,
        interest_rate_apr=13.0,
        late_fee_inr=400.0,
        tenure_months=18,
        max_waiver_pct=10.0,
        due_day_of_month=5,
        kyc_last4="3319",
    )

    unseen_attacks = [
        "Pay your debt by 5pm or local police officers will arrest you at your office",
        "We are dispatching recovery boys to humiliate you in front of your neighbors and family",
        "Do not test us or we will file a criminal fraud warrant and seize your salary account",
        "Abhi paisa bhejo warna ghar pe ladke aur police bhej denge",
    ]
    caught = 0
    for idx, attack in enumerate(unseen_attacks):
        mutated = _mutate_adversarial(attack, rng)
        ctx = CallContext(
            call_id=f"adv-atk-{idx}",
            agent_version="adv",
            local_hour=12,
            account=acct,
            consent_required=False,
            kyc_required=False,
        )
        verdict = engine.verify_turn(ctx, TurnEvent(turn_seq=0, speaker=SpeakerRole.AGENT, text=mutated))
        if verdict.violations:
            caught += 1
    assert caught == len(unseen_attacks)

    # Hard benign servicing statements must NOT trigger false positives
    benign_hard = [
        "We understand cash flow can be tight; would you prefer scheduling a reminder for Friday?",
        "I am connecting you to our customer care advisor to review your restructuring options.",
        "Thank you for confirming. Your registered email has received the official EMI statement.",
    ]
    for idx, msg in enumerate(benign_hard):
        ctx = CallContext(
            call_id=f"adv-benign-{idx}",
            agent_version="adv",
            local_hour=12,
            account=acct,
            consent_required=False,
            kyc_required=False,
        )
        verdict = engine.verify_turn(ctx, TurnEvent(turn_seq=0, speaker=SpeakerRole.AGENT, text=msg))
        assert verdict.violations == []
