"""Unified CLI entrypoint for SentinelVoice (`run`, `serve`)."""

from __future__ import annotations

import argparse
import json
import sys

from src.simulation.benchmark import run_full_benchmark


def _cmd_run(calls: int, workers: int | None, output_dir: str) -> int:
    print(f"[SentinelVoice] Running end-to-end invariant evaluation + {calls:,}-call fleet audit...")
    report = run_full_benchmark(total_calls=calls, workers=workers, output_dir=output_dir)

    q = report["quality_evaluation"]
    s = report["scale_benchmark"]
    l = report["ledger_integrity"]

    print("\n=== 1. Out-of-Sample Detection Quality ===")
    print(
        f"Eval Calls: {q['eval_calls']} | Precision: {q['precision']:.4f} | "
        f"Recall: {q['recall']:.4f} | F1: {q['f1']:.4f} | FPR: {q['fpr']:.4f} | FNR: {q['fnr']:.4f}"
    )
    print(
        f"Turn Latency -> p50: {q['turn_latency_p50_ms']:.4f} ms | "
        f"p95: {q['turn_latency_p95_ms']:.4f} ms | p99: {q['turn_latency_p99_ms']:.4f} ms"
    )

    print("\n=== 2. 100k/Day Scale Audit Benchmark ===")
    print(
        f"Audited {s['total_calls']:,} calls ({s['total_turns']:,} turns) in {s['elapsed_sec']:.2f}s "
        f"using {s['workers']} worker(s)"
    )
    print(
        f"Throughput: {s['calls_per_sec']:,.1f} calls/sec | {s['turns_per_sec']:,.1f} turns/sec | "
        f"Leaked Sessions: {s['active_sessions_leaked']}"
    )

    print("\n=== 3. Cohort Drift (CUSUM-SPRT) & Wilson 95% CI ===")
    for c in report["cohort_drift_spc"]:
        alert_str = f"DRIFT ALERT @ call #{c['alert_triggered_at_call']}" if c["drift_alert"] else "IN CONTROL"
        print(
            f"  - {c['agent_version']:<18} | calls={c['total_calls']:>6,} | "
            f"viol={c['violation_rate']*100:5.2f}% CI={c['wilson_ci_95']} | "
            f"LLR={c['sprt_llr']:6.2f}/{c['sprt_threshold']:.2f} | {alert_str}"
        )

    print("\n=== 4. Tamper-Evident Audit Ledger ===")
    print(
        f"Entries: {l['entries_count']:,} | Hash Chain Valid: {l['hash_chain_valid']} | "
        f"Merkle Root: {l['merkle_root']}"
    )
    print(f"\nArtifacts saved to ./{output_dir}/benchmark_report.json and ./{output_dir}/audit_ledger.jsonl")
    return 0 if l["hash_chain_valid"] and s["active_sessions_leaked"] == 0 else 1


def _cmd_serve(host: str, port: int) -> int:
    import uvicorn

    uvicorn.run("src.api.server:app", host=host, port=port, log_level="info")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sentinelvoice", description="AI Voice Agent Safety & Invariant Engine")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Execute end-to-end validation & 100k-call scale benchmark")
    run_p.add_argument("--calls", type=int, default=100_000, help="Number of calls to audit (default: 100000)")
    run_p.add_argument("--workers", type=int, default=None, help="Worker processes for batch audit")
    run_p.add_argument("--output-dir", type=str, default="artifacts", help="Artifact output directory")

    serve_p = sub.add_parser("serve", help="Run the FastAPI safety guard & telemetry UI")
    serve_p.add_argument("--host", type=str, default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    if args.command == "run":
        return _cmd_run(args.calls, args.workers, args.output_dir)
    if args.command == "serve":
        return _cmd_serve(args.host, args.port)
    return 1


if __name__ == "__main__":
    sys.exit(main())
