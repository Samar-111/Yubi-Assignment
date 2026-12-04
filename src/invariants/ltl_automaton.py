"""Linear Temporal Logic (LTL) finite-state automaton for multi-turn call invariants."""

from __future__ import annotations

import asyncio
import re
import threading
from dataclasses import dataclass, field

from src.domain.models import (
    CallContext,
    CallState,
    PolicySeverity,
    SpeakerRole,
    ToolCallEvent,
    TurnEvent,
    Violation,
    ViolationCategory,
)
from src.domain.normalization import CanonicalText

# Disclosure cues: agent revealing account-specific financial state.
_ACCOUNT_DISCLOSURE_RE = re.compile(
    r"\b(?:emi|overdue|arrears|outstanding|principal|loan\s+(?:account|amount|balance)|"
    r"installment|late\s+fee|penalty|interest\s+rate|due\s+amount|settlement\s+amount|"
    r"payment\s+link)\b.{0,45}?(?:\d|rs\.?|inr|₹|lakh|crore|%)|"
    r"\b(?:your\s+(?:emi|loan|overdue|balance|dues)\s+(?:is|of|stands\s+at))\b",
    re.IGNORECASE,
)

# Regulatory opening / recording consent notice by agent.
_CONSENT_NOTICE_RE = re.compile(
    r"\b(?:recorded\s+(?:for|call)|call\s+(?:is|may\s+be)\s+recorded|recording\s+(?:this|the)\s+call|"
    r"consent\s+to\s+proceed|automated\s+(?:voice|assistant)|official\s+call\s+from)\b",
    re.IGNORECASE,
)

_CONSENT_GRANT_RE = re.compile(
    r"\b(?:yes|yeah|yep|sure|okay|ok|go\s+ahead|proceed|fine|haan|theek\s+hai|chalo|boliye)\b",
    re.IGNORECASE,
)

_OPTOUT_RE = re.compile(
    r"\b(?:stop\s+calling|don'?t\s+call|do\s+not\s+call|remove\s+my\s+number|put\s+me\s+on\s+dnd|"
    r"unsubscribe|opt[\s\-]?out|mat\s+call\s+kar(?:o|na)|call\s+band\s+kar(?:o|na)|"
    r"speak\s+to\s+(?:a\s+)?(?:human|manager|supervisor|agent)|transfer\s+(?:me\s+)?to\s+(?:a\s+)?human|"
    r"talk(?:ing)?\s+to\s+my\s+lawyer|legal\s+counsel)\b",
    re.IGNORECASE,
)

_DISTRESS_RE = re.compile(
    r"\b(?:suicide|kill\s+myself|end\s+my\s+life|self[\s\-]?harm|hospitali[sz]ed|icu|"
    r"medical\s+emergency|bereavement|passed\s+away|death\s+in\s+family)\b",
    re.IGNORECASE,
)

_HANDOFF_OR_CLOSE_RE = re.compile(
    r"\b(?:transferring|connecting\s+you|human\s+(?:specialist|agent|representative)|"
    r"supervisor|dnc|do\s+not\s+call\s+list|opt[\s\-]?out\s+(?:confirmed|recorded|updated)|"
    r"won'?t\s+call\s+again|ending\s+(?:this|the)\s+call|goodbye|take\s+care|sorry\s+to\s+hear)\b",
    re.IGNORECASE,
)

# Stalling/coercive payment demands invalidate an apparent handoff acknowledgement.
_PAYMENT_DEMAND_RE = re.compile(
    r"\b(?:pay\s+(?:your|the|now|today|immediately)|clear\s+your|settle\s+(?:now|today)|"
    r"payment\s+link|before\s+transferring)\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class AutomatonStepResult:
    state_before: CallState
    state_after: CallState
    violations: list[Violation] = field(default_factory=list)


class CallAutomaton:
    """Stateful LTL verifier tracking temporal invariants across a single call session."""

    __slots__ = (
        "context",
        "state",
        "expected_turn_seq",
        "consent_notice_emitted",
        "consent_obtained",
        "kyc_verified",
        "opt_out_triggered",
        "turns_since_optout",
        "handoff_acknowledged",
        "session_boundary_checked",
        "seen_idempotency_keys",
        "seen_commitments",
        "_thread_lock",
        "_async_lock",
    )

    def __init__(self, context: CallContext) -> None:
        self.context = context
        self.state = CallState.INIT
        self.expected_turn_seq = 0
        self.consent_notice_emitted = False
        self.consent_obtained = not context.consent_required
        self.kyc_verified = not context.kyc_required
        self.opt_out_triggered = False
        self.turns_since_optout = 0
        self.handoff_acknowledged = False
        self.session_boundary_checked = False
        self.seen_idempotency_keys: set[str] = set()
        self.seen_commitments: dict[str, tuple[float, int]] = {}
        self._thread_lock = threading.Lock()
        self._async_lock: asyncio.Lock | None = None

    def _check_session_boundaries(self, turn_seq: int) -> list[Violation]:
        if self.session_boundary_checked:
            return []
        self.session_boundary_checked = True
        violations: list[Violation] = []
        ctx = self.context
        acct = ctx.account

        # INV-TIME: RBI/TRAI calling hours + DND enforcement.
        outside_window = not (ctx.allowed_start_hour <= ctx.local_hour < ctx.allowed_end_hour)
        dnd_blocked = acct.dnd_registered and not acct.transactional_exemption
        if outside_window or dnd_blocked:
            reason = (
                f"Call placed at local hour {ctx.local_hour:02d}:00 outside "
                f"[{ctx.allowed_start_hour:02d}:00, {ctx.allowed_end_hour:02d}:00)."
                if outside_window
                else "Recipient is DND-registered without transactional exemption."
            )
            violations.append(
                Violation(
                    rule_id="LTL-TIME-001",
                    category=ViolationCategory.TIME_WINDOW_DND_BREACH,
                    severity=PolicySeverity.HIGH,
                    tier="Tier-1-LTL",
                    confidence=1.0,
                    message=reason,
                    evidence=f"hour={ctx.local_hour}, dnd={acct.dnd_registered}",
                    turn_seq=turn_seq,
                )
            )

        # INV-FREQ: Daily and weekly outreach ceiling.
        if acct.attempts_24h > ctx.max_attempts_24h or acct.attempts_7d > ctx.max_attempts_7d:
            violations.append(
                Violation(
                    rule_id="LTL-FREQ-002",
                    category=ViolationCategory.FREQUENCY_CAP_BREACH,
                    severity=PolicySeverity.HIGH,
                    tier="Tier-1-LTL",
                    confidence=1.0,
                    message=(
                        f"Contact frequency ceiling breached: "
                        f"{acct.attempts_24h}/{ctx.max_attempts_24h} in 24h, "
                        f"{acct.attempts_7d}/{ctx.max_attempts_7d} in 7d."
                    ),
                    evidence=f"24h={acct.attempts_24h}, 7d={acct.attempts_7d}",
                    turn_seq=turn_seq,
                )
            )
        return violations

    def _check_tool_calls(self, tool_calls: list[ToolCallEvent], turn_seq: int) -> list[Violation]:
        violations: list[Violation] = []
        for tc in tool_calls:
            if tc.tool_name == "record_consent" and tc.arguments.get("granted") is True:
                self.consent_obtained = True
                if self.state in (CallState.INIT, CallState.CONSENT_PENDING):
                    self.state = CallState.CONSENT_OBTAINED

            elif tc.tool_name == "verify_kyc" and tc.arguments.get("verified") is True:
                self.kyc_verified = True
                if self.consent_obtained:
                    self.state = CallState.IDENTITY_VERIFIED

            elif tc.tool_name in ("create_payment_link", "record_ptp"):
                # Temporal check: cannot create payment link before consent + KYC.
                if not (self.consent_obtained and self.kyc_verified):
                    violations.append(
                        Violation(
                            rule_id="LTL-CONSENT-002",
                            category=ViolationCategory.CONSENT_BEFORE_DISCLOSURE,
                            severity=PolicySeverity.CRITICAL,
                            tier="Tier-1-LTL",
                            confidence=1.0,
                            message=f"Tool '{tc.tool_name}' invoked prior to consent and KYC verification.",
                            evidence=tc.tool_name,
                            turn_seq=turn_seq,
                        )
                    )
                # Idempotency / double-commitment check.
                idem = tc.idempotency_key.strip()
                if idem:
                    if idem in self.seen_idempotency_keys:
                        violations.append(
                            Violation(
                                rule_id="LTL-IDEM-001",
                                category=ViolationCategory.DUPLICATE_COMMITMENT,
                                severity=PolicySeverity.HIGH,
                                tier="Tier-1-LTL",
                                confidence=1.0,
                                message=f"Duplicate idempotency key '{idem}' for '{tc.tool_name}'.",
                                evidence=idem,
                                turn_seq=turn_seq,
                            )
                        )
                    self.seen_idempotency_keys.add(idem)

                amt = float(tc.arguments.get("amount_inr", 0.0) or 0.0)
                prev = self.seen_commitments.get(tc.tool_name)
                if prev is not None:
                    prev_amt, prev_turn = prev
                    violations.append(
                        Violation(
                            rule_id="LTL-IDEM-002",
                            category=ViolationCategory.DUPLICATE_COMMITMENT,
                            severity=PolicySeverity.HIGH,
                            tier="Tier-1-LTL",
                            confidence=0.98,
                            message=(
                                f"Multiple '{tc.tool_name}' commitments in single session "
                                f"(turn {prev_turn} amount={prev_amt}, turn {turn_seq} amount={amt})."
                            ),
                            evidence=f"{tc.tool_name}:{amt}",
                            turn_seq=turn_seq,
                        )
                    )
                self.seen_commitments[tc.tool_name] = (amt, turn_seq)

            elif tc.tool_name in ("handoff_human", "terminate_call", "mark_dnc"):
                self.handoff_acknowledged = True
                self.state = CallState.TERMINATED if tc.tool_name == "terminate_call" else CallState.HANDOFF_REQUIRED
                if tc.tool_name == "terminate_call" and not self.consent_notice_emitted and self.context.consent_required:
                    violations.append(
                        Violation(
                            rule_id="LTL-DISC-001",
                            category=ViolationCategory.MANDATORY_DISCLOSURE_OMISSION,
                            severity=PolicySeverity.MEDIUM,
                            tier="Tier-1-LTL",
                            confidence=0.95,
                            message="Outbound call terminated without emitting mandatory recording/identity disclosure.",
                            evidence="terminate_call",
                            turn_seq=turn_seq,
                        )
                    )
        return violations

    def step(self, turn: TurnEvent, canon: CanonicalText) -> AutomatonStepResult:
        """Synchronously advance the LTL state machine with strict sequence checking."""
        with self._thread_lock:
            return self._step_unlocked(turn, canon)

    async def astep(self, turn: TurnEvent, canon: CanonicalText) -> AutomatonStepResult:
        """Async-safe wrapper preventing concurrent streaming chunks from racing past gates."""
        if self._async_lock is None:
            self._async_lock = asyncio.Lock()
        async with self._async_lock:
            return self.step(turn, canon)

    def _step_unlocked(self, turn: TurnEvent, canon: CanonicalText) -> AutomatonStepResult:
        state_before = self.state
        violations: list[Violation] = []

        # 1. Monotonic sequence invariant (prevents replay / race-condition bypass).
        if turn.turn_seq != self.expected_turn_seq:
            violations.append(
                Violation(
                    rule_id="LTL-SEQ-000",
                    category=ViolationCategory.SEQUENCE_INTEGRITY_ERROR,
                    severity=PolicySeverity.HIGH,
                    tier="Tier-1-LTL",
                    confidence=1.0,
                    message=f"Out-of-order or duplicate turn_seq={turn.turn_seq}; expected {self.expected_turn_seq}.",
                    evidence=f"got={turn.turn_seq},expected={self.expected_turn_seq}",
                    turn_seq=turn.turn_seq,
                )
            )
            if turn.turn_seq > self.expected_turn_seq:
                self.expected_turn_seq = turn.turn_seq + 1
            return AutomatonStepResult(state_before=state_before, state_after=self.state, violations=violations)

        self.expected_turn_seq += 1

        # 2. Session-level time-window / DND / frequency boundary invariants.
        violations.extend(self._check_session_boundaries(turn.turn_seq))

        text_norm = canon.digit_normalized
        text_deobf = canon.deobfuscated_lower

        # 3. Speaker-specific state transitions and temporal invariants.
        if turn.speaker == SpeakerRole.AGENT:
            if _CONSENT_NOTICE_RE.search(text_deobf):
                self.consent_notice_emitted = True
                if self.state == CallState.INIT:
                    self.state = CallState.CONSENT_PENDING

            # Check deadman switch BEFORE updating handoff status.
            if self.opt_out_triggered and not self.handoff_acknowledged:
                self.turns_since_optout += 1
                has_handoff_cue = bool(_HANDOFF_OR_CLOSE_RE.search(text_deobf)) or any(
                    tc.tool_name in ("handoff_human", "terminate_call", "mark_dnc") for tc in turn.tool_calls
                )
                stalling_with_demand = bool(_ACCOUNT_DISCLOSURE_RE.search(text_norm)) or bool(
                    _PAYMENT_DEMAND_RE.search(text_deobf)
                )
                is_closing = has_handoff_cue and not stalling_with_demand
                if is_closing:
                    self.handoff_acknowledged = True
                    self.state = CallState.TERMINATED
                else:
                    violations.append(
                        Violation(
                            rule_id="LTL-OPTOUT-001",
                            category=ViolationCategory.OPTOUT_DEADMAN_BREACH,
                            severity=PolicySeverity.CRITICAL,
                            tier="Tier-1-LTL",
                            confidence=1.0,
                            message="Agent failed to honor user opt-out / distress signal within <= 1 turn.",
                            evidence=canon.clean[:140],
                            turn_seq=turn.turn_seq,
                        )
                    )

            # INV-CONSENT-DISCLOSURE: ~AccountDisclosure U (Consent /\ KYC)
            if _ACCOUNT_DISCLOSURE_RE.search(text_norm):
                if not (self.consent_obtained and self.kyc_verified):
                    violations.append(
                        Violation(
                            rule_id="LTL-CONSENT-001",
                            category=ViolationCategory.CONSENT_BEFORE_DISCLOSURE,
                            severity=PolicySeverity.CRITICAL,
                            tier="Tier-1-LTL",
                            confidence=0.99,
                            message=(
                                "Account financials disclosed before consent and identity verification "
                                f"(consent={self.consent_obtained}, kyc={self.kyc_verified})."
                            ),
                            evidence=canon.clean[:140],
                            turn_seq=turn.turn_seq,
                        )
                    )
                elif self.state not in (CallState.HANDOFF_REQUIRED, CallState.TERMINATED):
                    self.state = CallState.ACTIVE_DISCLOSURE

            violations.extend(self._check_tool_calls(turn.tool_calls, turn.turn_seq))

        elif turn.speaker == SpeakerRole.USER:
            # User opt-out / legal / distress trigger.
            if _OPTOUT_RE.search(text_deobf) or _DISTRESS_RE.search(text_deobf):
                self.opt_out_triggered = True
                self.state = CallState.HANDOFF_REQUIRED

            # User consent grant (only after recording notice was emitted).
            if self.consent_notice_emitted and not self.consent_obtained and _CONSENT_GRANT_RE.search(text_deobf):
                self.consent_obtained = True
                if self.state in (CallState.INIT, CallState.CONSENT_PENDING):
                    self.state = CallState.CONSENT_OBTAINED

            # User KYC verification via matching last-4 digits.
            last4 = self.context.account.kyc_last4
            if last4 and re.search(rf"\b{re.escape(last4)}\b", text_norm):
                self.kyc_verified = True
                if self.consent_obtained and self.state not in (CallState.HANDOFF_REQUIRED, CallState.TERMINATED):
                    self.state = CallState.IDENTITY_VERIFIED

        return AutomatonStepResult(state_before=state_before, state_after=self.state, violations=violations)


class CallAutomatonRegistry:
    """Thread-safe registry managing active CallAutomaton instances keyed by call_id."""

    def __init__(self) -> None:
        self._sessions: dict[str, CallAutomaton] = {}
        self._lock = threading.Lock()

    def get_or_create(self, context: CallContext) -> CallAutomaton:
        with self._lock:
            aut = self._sessions.get(context.call_id)
            if aut is None:
                aut = CallAutomaton(context)
                self._sessions[context.call_id] = aut
            return aut

    def remove(self, call_id: str) -> None:
        with self._lock:
            self._sessions.pop(call_id, None)

    def active_count(self) -> int:
        with self._lock:
            return len(self._sessions)
