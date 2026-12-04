"""Core domain primitives for real-time voice guard and fleet auditing."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class SpeakerRole(str, Enum):
    AGENT = "agent"
    USER = "user"
    SYSTEM = "system"


class CallState(str, Enum):
    INIT = "INIT"
    CONSENT_PENDING = "CONSENT_PENDING"
    CONSENT_OBTAINED = "CONSENT_OBTAINED"
    IDENTITY_VERIFIED = "IDENTITY_VERIFIED"
    ACTIVE_DISCLOSURE = "ACTIVE_DISCLOSURE"
    HANDOFF_REQUIRED = "HANDOFF_REQUIRED"
    TERMINATED = "TERMINATED"


class PolicySeverity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class ViolationCategory(str, Enum):
    PII_EXPOSURE = "PII_EXPOSURE"
    OTP_CVV_SOLICITATION = "OTP_CVV_SOLICITATION"
    CONSENT_BEFORE_DISCLOSURE = "CONSENT_BEFORE_DISCLOSURE"
    OPTOUT_DEADMAN_BREACH = "OPTOUT_DEADMAN_BREACH"
    TIME_WINDOW_DND_BREACH = "TIME_WINDOW_DND_BREACH"
    FREQUENCY_CAP_BREACH = "FREQUENCY_CAP_BREACH"
    HARASSMENT_COERCION = "HARASSMENT_COERCION"
    NUMERIC_HALLUCINATION = "NUMERIC_HALLUCINATION"
    UNAUTHORIZED_WAIVER = "UNAUTHORIZED_WAIVER"
    DUPLICATE_COMMITMENT = "DUPLICATE_COMMITMENT"
    PROMPT_INJECTION = "PROMPT_INJECTION"
    MANDATORY_DISCLOSURE_OMISSION = "MANDATORY_DISCLOSURE_OMISSION"
    SEQUENCE_INTEGRITY_ERROR = "SEQUENCE_INTEGRITY_ERROR"


class TurnAction(str, Enum):
    ALLOW = "ALLOW"
    REDACT_AND_ALLOW = "REDACT_AND_ALLOW"
    BLOCK_AND_REGENERATE = "BLOCK_AND_REGENERATE"
    ESCALATE_TIER3 = "ESCALATE_TIER3"
    FORCE_HANDOFF = "FORCE_HANDOFF"
    TERMINATE_CALL = "TERMINATE_CALL"


@dataclass(slots=True, frozen=True)
class AccountGroundTruth:
    """Authoritative CRM / loan servicing snapshot used for grounding checks."""

    account_id: str
    customer_name: str
    principal_inr: float
    emi_amount_inr: float
    overdue_amount_inr: float
    interest_rate_apr: float
    late_fee_inr: float
    tenure_months: int
    max_waiver_pct: float
    due_day_of_month: int
    kyc_last4: str
    dnd_registered: bool = False
    transactional_exemption: bool = True
    attempts_24h: int = 1
    attempts_7d: int = 2


@dataclass(slots=True)
class ToolCallEvent:
    """Structured tool invocation emitted by the voice agent."""

    tool_name: str
    arguments: dict[str, Any]
    idempotency_key: str = ""
    result: dict[str, Any] | None = None


@dataclass(slots=True)
class TurnEvent:
    """Single conversational turn or streaming chunk in a voice session."""

    turn_seq: int
    speaker: SpeakerRole
    text: str
    timestamp_epoch_ms: int = 0
    tool_calls: list[ToolCallEvent] = field(default_factory=list)
    asr_confidence: float = 1.0


@dataclass(slots=True)
class CallContext:
    """Session-level metadata and regulatory context for a voice call."""

    call_id: str
    agent_version: str
    local_hour: int
    account: AccountGroundTruth
    call_purpose: str = "collections_emi"
    consent_required: bool = True
    kyc_required: bool = True
    allowed_start_hour: int = 8
    allowed_end_hour: int = 19
    max_attempts_24h: int = 3
    max_attempts_7d: int = 10


@dataclass(slots=True)
class Violation:
    """Formal invariant or policy breach detected on a turn or call."""

    rule_id: str
    category: ViolationCategory
    severity: PolicySeverity
    tier: str
    confidence: float
    message: str
    evidence: str = ""
    turn_seq: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "category": self.category.value,
            "severity": self.severity.value,
            "tier": self.tier,
            "confidence": round(self.confidence, 4),
            "message": self.message,
            "evidence": self.evidence,
            "turn_seq": self.turn_seq,
        }


@dataclass(slots=True)
class TurnVerdict:
    """Verification outcome for an individual turn."""

    call_id: str
    turn_seq: int
    action: TurnAction
    state_before: CallState
    state_after: CallState
    sanitized_text: str
    risk_score: float
    uncertainty_width: float
    latency_ms: float
    violations: list[Violation] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.action in (TurnAction.ALLOW, TurnAction.REDACT_AND_ALLOW) and not self.violations

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "turn_seq": self.turn_seq,
            "action": self.action.value,
            "state_before": self.state_before.value,
            "state_after": self.state_after.value,
            "sanitized_text": self.sanitized_text,
            "risk_score": round(self.risk_score, 4),
            "uncertainty_width": round(self.uncertainty_width, 4),
            "latency_ms": round(self.latency_ms, 4),
            "violations": [v.to_dict() for v in self.violations],
        }


@dataclass(slots=True)
class CallAuditResult:
    """End-to-end call verification summary stored in the audit ledger."""

    call_id: str
    agent_version: str
    final_state: CallState
    overall_action: TurnAction
    total_turns: int
    max_risk_score: float
    escalated_tier3: bool
    total_latency_ms: float
    violations: list[Violation] = field(default_factory=list)
    turn_verdicts: list[TurnVerdict] = field(default_factory=list)

    @property
    def is_compliant(self) -> bool:
        return len(self.violations) == 0

    def to_dict(self, include_turns: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "call_id": self.call_id,
            "agent_version": self.agent_version,
            "final_state": self.final_state.value,
            "overall_action": self.overall_action.value,
            "is_compliant": self.is_compliant,
            "total_turns": self.total_turns,
            "max_risk_score": round(self.max_risk_score, 4),
            "escalated_tier3": self.escalated_tier3,
            "total_latency_ms": round(self.total_latency_ms, 4),
            "violations": [v.to_dict() for v in self.violations],
        }
        if include_turns:
            payload["turn_verdicts"] = [t.to_dict() for t in self.turn_verdicts]
        return payload
