"""Empirical evaluation & 100,000-call scale benchmark runner."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from src.audit.pipeline import VoiceSafetyEngine
from src.simulation.generator import generate_labeled_eval_set, stream_synthetic_calls


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def evaluate_detection_quality(num_calls: int = 1200) -> dict[str, Any]:
    """Compute Precision, Recall, F1, FPR, and FNR on balanced out-of-sample calls."""
    engine = VoiceSafetyEngine(enable_ledger=False, enable_spc=False)
    eval_calls = generate_labeled_eval_set(num_calls=num_calls)

    tp = fp = tn = fn = 0
    turn_latencies: list[float] = []
    for item in eval_calls:
        res = engine.audit_call(item.context, item.turns, record_audit=False)
        predicted_viol = not res.is_compliant
        if item.expected_violated and predicted_viol:
            tp += 1
        elif (not item.expected_violated) and predicted_viol:
            fp += 1
        elif (not item.expected_violated) and (not predicted_viol):
            tn += 1
        else:
            fn += 1
        for tv in res.turn_verdicts:
            turn_latencies.append(tv.latency_ms)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    turn_latencies.sort()

    return {
        "eval_calls": num_calls,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "turn_latency_p50_ms": round(_percentile(turn_latencies, 50), 4),
        "turn_latency_p95_ms": round(_percentile(turn_latencies, 95), 4),
        "turn_latency_p99_ms": round(_percentile(turn_latencies, 99), 4),
    }


def run_full_benchmark(
    total_calls: int = 100_000,
    workers: int | None = None,
    output_dir: str | Path = "artifacts",
) -> dict[str, Any]:
    """Run labeled validation + full 100k-call throughput, SPRT drift, and ledger integrity proof."""
    quality = evaluate_detection_quality(num_calls=1200)

    worker_count = workers if workers is not None else min(4, max(1, os.cpu_count() or 1))
    engine = VoiceSafetyEngine(enable_ledger=True, enable_spc=True, max_retained_details=250)

    total_turns = 0
    total_flagged = 0
    total_escalated = 0

    t_start = time.perf_counter()
    for chunk in stream_synthetic_calls(total_calls=total_calls, chunk_size=5000):
        results = engine.audit_batch(chunk, workers=worker_count, chunk_size=1250)
        for res in results:
            total_turns += res.total_turns
            if not res.is_compliant:
                total_flagged += 1
            if res.escalated_tier3:
                total_escalated += 1
    elapsed_sec = time.perf_counter() - t_start

    assert engine.ledger is not None
    assert engine.drift_monitor is not None

    chain_valid, bad_seq = engine.ledger.verify_chain()
    merkle_root = engine.ledger.merkle_root()
    cohorts = [
        {
            "agent_version": r.agent_version,
            "total_calls": r.total_calls,
            "violating_calls": r.violating_calls,
            "violation_rate": round(r.violation_rate, 5),
            "wilson_ci_95": [round(r.ci_low, 5), round(r.ci_high, 5)],
            "ewma_rate": round(r.ewma_rate, 5),
            "sprt_llr": round(r.sprt_llr, 3),
            "sprt_threshold": round(r.sprt_threshold, 3),
            "drift_alert": r.drift_alert,
            "alert_triggered_at_call": r.alert_triggered_at_call,
        }
        for r in engine.drift_monitor.reports()
    ]

    report: dict[str, Any] = {
        "quality_evaluation": quality,
        "scale_benchmark": {
            "total_calls": total_calls,
            "total_turns": total_turns,
            "workers": worker_count,
            "elapsed_sec": round(elapsed_sec, 3),
            "calls_per_sec": round(total_calls / elapsed_sec, 1) if elapsed_sec > 0 else 0.0,
            "turns_per_sec": round(total_turns / elapsed_sec, 1) if elapsed_sec > 0 else 0.0,
            "flagged_calls": total_flagged,
            "escalated_tier3_calls": total_escalated,
            "active_sessions_leaked": engine.automata.active_count(),
        },
        "ledger_integrity": {
            "entries_count": len(engine.ledger.entries),
            "hash_chain_valid": chain_valid,
            "first_corrupted_seq": bad_seq,
            "merkle_root": merkle_root,
        },
        "cohort_drift_spc": cohorts,
    }

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    engine.ledger.export_jsonl(out_path / "audit_ledger.jsonl")
    return report
