# SentinelVoice — AI Voice Agent Safety & Invariant Verification

**Yubi Engineering Campus Challenge — Problem Statement 4**

`SentinelVoice` is a deterministic-first, tiered verification and continuous compliance auditing framework designed to protect and audit autonomous fintech voice agents operating at **100,000+ daily calls** (~700,000+ conversational turns/day) with sub-millisecond per-turn guardrail latency.

## Architecture Overview

```
Voice Turn / Tool Call Stream (ASR + LLM Draft + Tool Args + CRM Context)
   │
   ├──► Tier 0: Canonical Normalization & Deterministic PII Guard (< 0.05 ms)
   │      • Unicode NFKC, Cyrillic/Greek homoglyph folding, zero-width stripping
   │      • Spoken-word & Indian-scale ASR number parsing ("one lakh", "double nine")
   │      • Verhoeff D5 (12-digit Aadhaar), Luhn mod-10 (Cards), PAN, UPI, OTP/CVV solicitation
   │
   ├──► Tier 1: Formal LTL State Automaton & CRM Grounding (< 0.05 ms)
   │      • INV-CONSENT-001: G(¬AccountDisclosure U (Consent ∧ KYC))
   │      • INV-OPTOUT-001:  G((OptOut ∨ Distress) → X(Handoff ∨ Terminate)) [anti-stalling]
   │      • INV-TIME / FREQ: Local calling window [08:00, 19:00), DND, 24h/7d contact caps
   │      • INV-IDEM / GRD:  Idempotent tool commitments, APR/EMI/waiver cap grounding
   │
   ├──► Tier 2: Calibrated Semantic Risk & Cross-Turn Injection (< 0.15 ms)
   │      • Memoized hashed word + char 3-gram logistic scorer with Platt calibration
   │      • Conformal abstention band [0.42, 0.68] → Tier-3 selective escalation
   │      • Sliding-window cross-turn split-token prompt injection & base64 exfiltration check
   │
   └──► Continuous Fleet Audit Layer
          • Page-CUSUM resetting Wald SPRT + EWMA + Wilson 95% CI drift detection
          • SHA-256 hash-chained & Merkle-root tamper-evident audit ledger
```

## Repository Structure

```
Yubi-Assignment/
├── README.md                  # Architecture, execution flow, and one-command run instructions
├── SUBMISSION.md              # Technical engineering write-up (<= 800 words)
├── Dockerfile                 # Reproducible container with pinned dependencies
├── Makefile                   # One-command automation (`make run`, `make test`, `make serve`)
├── pyproject.toml             # Project metadata & pytest configuration
├── requirements.txt           # Strictly pinned runtime & test dependencies
├── data/
│   └── sample_policies.json   # Declarative policy ruleset (RBI FPC / TRAI / DPDP)
├── src/
│   ├── domain/                # Immutable models, Unicode/homoglyph/ASR normalization
│   ├── invariants/            # LTL state automaton, Verhoeff/Luhn PII guard, CRM grounder
│   ├── detection/             # Calibrated semantic risk classifier & split-turn injection detector
│   ├── audit/                 # SHA-256 Merkle ledger, CUSUM-SPRT monitor, async/batch pipeline
│   ├── simulation/            # Procedural adversarial call generator & 100k-call benchmark
│   ├── api/                   # FastAPI real-time guard API + Safety Telemetry Console UI
│   └── cli.py                 # Unified CLI (`run`, `serve`)
└── tests/                     # Unit, LTL invariant, concurrency, adversarial, & API suites
```

## One-Command End-to-End Execution (< 3 Minutes)

### Option 1: Docker (Recommended for Reproducible Evaluation)
```bash
docker build -t sentinelvoice:latest . && docker run --rm sentinelvoice:latest
```

### Option 2: Make (Linux/macOS)
```bash
make run
```

### Option 3: Direct Python CLI (Windows / Local Virtualenv)
```bash
pip install -r requirements.txt
python -m pytest -v
python -m src.cli run --calls 100000
```

This runs the automated test suite followed by the full **100,000-call** end-to-end fleet audit, outputting out-of-sample precision/recall/F1, p50/p95/p99 turn latencies, CUSUM-SPRT cohort drift alerts, and cryptographic ledger verification to stdout and `artifacts/benchmark_report.json`.

## Live Safety Telemetry Console & Voice Agent Simulator (UI)

```bash
python -m src.cli serve --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000` for the interactive Safety Console featuring:
- **Talk to AI Voice Agent**: Speak via browser microphone (`SpeechRecognition`) or type as a customer against Compliant (`v1.4`), Drifted (`v1.5`), or Coercive (`v1.6`) agent personas with live TTS playback and real-time draft interception.
- **Fleet Drift & Telemetry**: Live CUSUM-SPRT cohort alerts, Wilson 95% CIs, SHA-256 Merkle verification status, Turn Guard playground, and turn-by-turn LTL state-transition inspection.
