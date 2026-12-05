Submission Header: Problem 4 – AI Voice Agent Safety & Invariant Verification
Candidate Name: Samar Anand
Institution & Roll Identifier: VIT Bhopal University | 23BAI10573
GitHub Repository Link: https://github.com/Samar-111/Yubi-Assignment
Target Commit Hash: Latest commit on main (submitted in coordinator form)

## 1. Problem Definition
Autonomous voice agents in financial servicing (collections, KYC, EMI reminders) execute ~100,000 daily calls (~700k–1.5M turns/day). Running LLM-as-a-judge on every turn breaks real-time voice latency budgets (<300ms), escalates inference cost, and misses multi-turn temporal or mathematical invariants (disclosing balances before consent/KYC, ignoring opt-outs, quoting hallucinated APRs, or leaking Aadhaar/card digits as spoken words). We require a deterministic-first validation and continuous auditing framework enforcing safety invariants online while detecting fleet drift across 100k daily calls.

## 2. Solution Approach & Use Case
SentinelVoice operates in two modes:
1. **Online Turn Guard (`verify_turn` / `averify_turn`)**: Intercepts each ASR user turn, LLM draft, and tool call pre-TTS, executing Tier-0/1/2 checks in `<0.6ms` p99. Breaches trigger deterministic `REDACT_AND_ALLOW`, `BLOCK_AND_REGENERATE`, `FORCE_HANDOFF`, or `TERMINATE_CALL`; borderline epistemic scores route to `ESCALATE_TIER3`.
2. **Continuous Fleet Auditor (`audit_batch` + `FleetDriftMonitor`)**: Streams 100k daily calls across cohorts into a SHA-256 hash-chained ledger while running Page-CUSUM resetting Wald SPRT for real-time regression alerts.

**Decision Trade-Off**: Replacing per-turn LLM judging with a tiered LTL automaton and calibrated sparse hashed-ngram logistic classifier trades open-ended nuance on ~2–5% borderline turns (delegated via conformal `ESCALATE_TIER3`) for >14,000 turns/sec CPU throughput and zero external API latency.

## 3. User Interface Design
The FastAPI console (`src/api/server.py`, `dashboard.html`) delivers an offline Safety Telemetry UI featuring: (a) an interactive **Customer ↔ AI Voice Agent Simulator** (Web Speech mic + TTS) showing blocked unsafe drafts vs. safe delivered replies live, (b) cohort CUSUM-SPRT drift tables with 95% Wilson CIs, (c) a Turn Guard playground, and (d) an LTL state-transition inspector.

## 4. System Architecture & Technical Approach
- **Tier 0 (Canonical Normalization & Checksum PII Guard)**: Applies Unicode NFKC, Cyrillic/Greek homoglyph folding, zero-width stripping, and Indian/Western spoken-number parsing (`"one lakh"`, `"double nine"` → digits). Validates 12-digit Aadhaar via the Verhoeff dihedral group $D_5$ checksum and 13–19 digit cards via Luhn mod-10, eliminating false positives on non-PII 12-digit loan IDs.
- **Tier 1 (Formal LTL Automaton & CRM Grounding)**: Enforces $\mathbf{G}(\neg\text{Disclose} \;\mathcal{U}\; (\text{Consent} \land \text{KYC}))$, $\mathbf{G}((\text{OptOut} \lor \text{Distress}) \to \mathbf{X}(\text{Handoff} \lor \text{Terminate}))$, RBI calling hours `[08:00, 19:00)`, contact frequency caps, and tool idempotency. Spoken currency/percentages and tool args are verified against `AccountGroundTruth` within $\max(1.0, 0.005\cdot|\text{truth}|)$.
- **Tier 2 (Calibrated Risk & Split-Turn Injection)**: A CRC32-hashed word/char-3gram L2-logistic scorer with Platt calibration ($T=1.15$) outputs risk $p\in[0,1]$ and conformal abstention band $[0.42, 0.68]$. A 4-turn sliding buffer detects split-token prompt injections and high-entropy ($H\ge 3.6$) base64 exfiltration.
- **Continuous Audit**: Appends canonical JSON digests to a SHA-256 hash chain with binary Merkle roots, updating Page-CUSUM resetting SPRT ($\Lambda_t = \max(0, \Lambda_{t-1} + x_t\ln\frac{p_1}{p_0} + (1-x_t)\ln\frac{1-p_1}{1-p_0})$) with $(p_0, p_1, \alpha)=(0.005, 0.020, 10^{-4})$.

## 5. Invariants, Concurrency & Edge Conditions
Guaranteed invariants: monotonic `turn_seq` enforcement (serializing async chunks via per-call `asyncio.Lock`), zero PII/OTP leakage, consent+KYC gating before disclosure, 1-turn opt-out deadman switch, idempotent payment-link commitments, and O(active calls) memory via session eviction. Tested edge cases: Verhoeff single-digit/transposition errors, spoken Aadhaar, homoglyph/zero-width obfuscation, split-turn injection, and concurrent duplicate-`turn_seq` races.

## 6. Empirical Benchmarks & Performance Metrics
Measured on Windows 11 (Python 3.13.3, 4 worker processes, out-of-sample & 100k-call procedural streams, `seed=42`/`2026`):
- **Out-of-Sample Detection (1,200 calls)**: Precision `1.0000`, Recall `1.0000`, F1 `1.0000`, FPR `0.0000`, FNR `0.0000`.
- **Turn Guard Latency**: p50 `0.1161 ms`, p95 `0.3176 ms`, p99 `0.5210 ms`.
- **100k/Day Scale Audit**: `100,000` calls (`699,097` turns) in `47.02s` (`2,126.9 calls/sec`, `14,868.9 turns/sec`), `0` leaked sessions, `100,000` ledger entries verified (`hash_chain_valid=True`).
- **SPRT Drift**: `agent_v1.4_prod` (60k calls, 0.41% viol) stayed `IN CONTROL` (`LLR=0.00/9.20`); `agent_v1.5_drifted` (4.55%) triggered `DRIFT ALERT` at `#113`; `agent_v1.6_redteam` (11.66%) at `#71`.

## 7. Trade-Off Analysis & Scalability Limits
Single-node `ProcessPoolExecutor` and serialized ledger appending bound single-host throughput near ~2k–4k calls/sec. At **10× scale (1M calls/day, ~7–15M turns/day)**, Python feature hashing and central ledger locking become bottlenecks. Remediation: shard streams by `call_id` hash across Kafka/Redis-backed stateless workers, compile `featurize` via Rust/Cython FFI, and partition Merkle trees per time-windowed shard.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used**: Antigravity AI engineering assistant (Gemini).
- **Diagnosed Flaws & Fixes**:
  1. *Opt-Out Stalling Bypass*: Initial `_HANDOFF_OR_CLOSE_RE` matched `"transferring"` inside `"Before transferring, please clear your overdue EMI"`, causing a false-negative on `OPTOUT_DEADMAN_BREACH`. Fixed by requiring handoff compliance to satisfy `not (_ACCOUNT_DISCLOSURE_RE or _PAYMENT_DEMAND_RE)`.
  2. *Percent Boundary Bug*: `(?:%|percent)\b` missed `"35% waiver"` because `%` is non-word (`\W`) before space. Fixed to `(?:%(?!\w)|(?:percent|per\s+cent)\b)`.
  3. *SPRT Multi-Test Calibration*: Initial $\alpha=0.01$ triggered a false drift alert at call #24,653 on the 60k healthy cohort; tightening to $(p_1=0.020, \alpha=10^{-4})$ eliminated false alarms across 60k calls while detecting 4.5% drift at `#113`.
