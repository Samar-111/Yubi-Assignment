"""Tests for cryptographic audit ledger, CUSUM-SPRT drift alarms, and batch throughput."""

from __future__ import annotations

import random

from src.audit.drift_spc import FleetDriftMonitor, wilson_confidence_interval
from src.audit.ledger import AuditEntry, TamperEvidentLedger
from src.audit.pipeline import VoiceSafetyEngine
from src.simulation.generator import stream_synthetic_calls


def test_ledger_hash_chain_tamper_detection() -> None:
    engine = VoiceSafetyEngine(enable_ledger=True, enable_spc=True)
    for chunk in stream_synthetic_calls(total_calls=60, chunk_size=60, seed=12):
        engine.audit_batch(chunk, workers=1)

    assert engine.ledger is not None
    ok, bad = engine.ledger.verify_chain()
    assert ok and bad is None
    root_before = engine.ledger.merkle_root()
    assert len(root_before) == 64

    # Tamper with entry #17 (flip is_compliant flag)
    target = engine.ledger.entries[17]
    engine.ledger.entries[17] = AuditEntry(
        seq=target.seq,
        call_id=target.call_id,
        agent_version=target.agent_version,
        is_compliant=not target.is_compliant,
        overall_action=target.overall_action,
        violation_count=target.violation_count,
        payload_digest=target.payload_digest,
        prev_hash=target.prev_hash,
        record_hash=target.record_hash,
    )
    ok_after, bad_seq = engine.ledger.verify_chain()
    assert not ok_after
    assert bad_seq == 17


def test_sprt_zero_false_alarm_and_fast_drift_detection() -> None:
    rng = random.Random(55)
    mon = FleetDriftMonitor(p0=0.005, p1=0.025, alpha=0.01, beta=0.01)

    # 3,000 healthy calls at baseline rate 0.4% -> should remain in control
    for _ in range(3000):
        mon.observe("v_healthy", rng.random() < 0.004)

    # 1,000 healthy calls followed by sudden 5% regression -> CUSUM-SPRT must alert rapidly
    for _ in range(1000):
        mon.observe("v_regressed", rng.random() < 0.004)
    for _ in range(800):
        mon.observe("v_regressed", rng.random() < 0.05)

    reports = {r.agent_version: r for r in mon.reports()}
    assert not reports["v_healthy"].drift_alert
    assert reports["v_regressed"].drift_alert
    assert reports["v_regressed"].alert_triggered_at_call is not None
    assert reports["v_regressed"].alert_triggered_at_call <= 1800

    lo, hi = wilson_confidence_interval(50, 1000)
    assert 0.03 < lo < 0.05 < hi < 0.07


def test_batch_audit_releases_all_session_memory() -> None:
    engine = VoiceSafetyEngine(enable_ledger=True, enable_spc=True)
    for chunk in stream_synthetic_calls(total_calls=1000, chunk_size=500, seed=7):
        engine.audit_batch(chunk, workers=1)
    assert engine.automata.active_count() == 0
    assert engine.ledger is not None
    assert len(engine.ledger.entries) == 1000
    assert engine.ledger.verify_chain() == (True, None)
