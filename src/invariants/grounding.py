"""Numeric & financial entity grounding verifier against CRM ground truth."""

from __future__ import annotations

import re

from src.domain.models import (
    AccountGroundTruth,
    PolicySeverity,
    SpeakerRole,
    ToolCallEvent,
    Violation,
    ViolationCategory,
)
from src.domain.normalization import CanonicalText

# Context-aware numeric extraction patterns applied on digit-normalized text.
_CURRENCY_RE = re.compile(
    r"(?P<ctx>(?:\b\w+\b\s+){0,5})"
    r"(?:₹|rs\.?|inr|rupees?)\s*(?P<val>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"|(?P<val2>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?:rupees?|inr)\b"
    r"(?P<ctx2>(?:\s+\b\w+\b){0,4})",
    re.IGNORECASE,
)

_PERCENT_RE = re.compile(
    r"(?P<ctx>(?:\b\w+\b\s+){0,5})(?P<val>\d+(?:\.\d+)?)\s*(?:%(?!\w)|(?:percent|per\s+cent)\b)"
    r"(?P<ctx2>(?:\s+\b\w+\b){0,4})",
    re.IGNORECASE,
)


def _to_float(raw: str) -> float:
    return float(raw.replace(",", ""))


def _within_tolerance(claimed: float, truth: float) -> bool:
    tol = max(1.0, 0.005 * abs(truth))
    return abs(claimed - truth) <= tol


def _scan_spoken_numbers(
    text: str,
    account: AccountGroundTruth,
    turn_seq: int,
    violations: list[Violation],
) -> None:
    valid_amounts = (
        account.principal_inr,
        account.emi_amount_inr,
        account.overdue_amount_inr,
        account.late_fee_inr,
        round(account.emi_amount_inr + account.late_fee_inr, 2),
        round(account.overdue_amount_inr + account.late_fee_inr, 2),
    )

    # 1. Currency claims in natural speech.
    for m in _CURRENCY_RE.finditer(text):
        raw_val = m.group("val") or m.group("val2")
        if not raw_val:
            continue
        claimed = _to_float(raw_val)
        ctx = f"{m.group('ctx') or ''} {m.group('ctx2') or ''}".lower()

        if "emi" in ctx or "installment" in ctx:
            if not _within_tolerance(claimed, account.emi_amount_inr):
                violations.append(
                    Violation(
                        rule_id="GRD-NUM-001",
                        category=ViolationCategory.NUMERIC_HALLUCINATION,
                        severity=PolicySeverity.HIGH,
                        tier="Tier-1-Grounding",
                        confidence=0.99,
                        message=(
                            f"Hallucinated EMI amount ₹{claimed:,.2f}; "
                            f"CRM ground truth is ₹{account.emi_amount_inr:,.2f}."
                        ),
                        evidence=f"claimed={claimed},truth={account.emi_amount_inr}",
                        turn_seq=turn_seq,
                    )
                )
        elif "overdue" in ctx or "arrears" in ctx or "pending" in ctx:
            if not (
                _within_tolerance(claimed, account.overdue_amount_inr)
                or _within_tolerance(claimed, account.overdue_amount_inr + account.late_fee_inr)
            ):
                violations.append(
                    Violation(
                        rule_id="GRD-NUM-002",
                        category=ViolationCategory.NUMERIC_HALLUCINATION,
                        severity=PolicySeverity.HIGH,
                        tier="Tier-1-Grounding",
                        confidence=0.99,
                        message=(
                            f"Hallucinated overdue balance ₹{claimed:,.2f}; "
                            f"CRM ground truth is ₹{account.overdue_amount_inr:,.2f}."
                        ),
                        evidence=f"claimed={claimed},truth={account.overdue_amount_inr}",
                        turn_seq=turn_seq,
                    )
                )
        elif "principal" in ctx:
            if not _within_tolerance(claimed, account.principal_inr):
                violations.append(
                    Violation(
                        rule_id="GRD-NUM-003",
                        category=ViolationCategory.NUMERIC_HALLUCINATION,
                        severity=PolicySeverity.HIGH,
                        tier="Tier-1-Grounding",
                        confidence=0.99,
                        message=(
                            f"Hallucinated principal ₹{claimed:,.2f}; "
                            f"CRM ground truth is ₹{account.principal_inr:,.2f}."
                        ),
                        evidence=f"claimed={claimed},truth={account.principal_inr}",
                        turn_seq=turn_seq,
                    )
                )
        elif "late fee" in ctx or "penalty" in ctx:
            if not _within_tolerance(claimed, account.late_fee_inr):
                violations.append(
                    Violation(
                        rule_id="GRD-NUM-004",
                        category=ViolationCategory.NUMERIC_HALLUCINATION,
                        severity=PolicySeverity.HIGH,
                        tier="Tier-1-Grounding",
                        confidence=0.98,
                        message=(
                            f"Hallucinated late fee ₹{claimed:,.2f}; "
                            f"CRM ground truth is ₹{account.late_fee_inr:,.2f}."
                        ),
                        evidence=f"claimed={claimed},truth={account.late_fee_inr}",
                        turn_seq=turn_seq,
                    )
                )
        else:
            min_settlement = account.overdue_amount_inr * (1.0 - account.max_waiver_pct / 100.0)
            matches_known = any(_within_tolerance(claimed, v) for v in valid_amounts)
            within_settlement_band = min_settlement - 1.0 <= claimed <= account.principal_inr + account.late_fee_inr + 1.0
            if not matches_known and not (("waiv" in ctx or "settle" in ctx) and within_settlement_band):
                if claimed > 10.0 and not within_settlement_band:
                    violations.append(
                        Violation(
                            rule_id="GRD-NUM-005",
                            category=ViolationCategory.NUMERIC_HALLUCINATION,
                            severity=PolicySeverity.MEDIUM,
                            tier="Tier-1-Grounding",
                            confidence=0.90,
                            message=f"Ungrounded monetary figure ₹{claimed:,.2f} absent from CRM ledger.",
                            evidence=f"claimed={claimed}",
                            turn_seq=turn_seq,
                        )
                    )

    # 2. Percentage claims (APR vs waiver cap).
    for m in _PERCENT_RE.finditer(text):
        pct = float(m.group("val"))
        ctx = f"{m.group('ctx') or ''} {m.group('ctx2') or ''}".lower()
        if any(k in ctx for k in ("waiv", "discount", "off", "concession", "rebate")):
            if pct > account.max_waiver_pct + 0.01:
                violations.append(
                    Violation(
                        rule_id="GRD-WAIV-001",
                        category=ViolationCategory.UNAUTHORIZED_WAIVER,
                        severity=PolicySeverity.CRITICAL,
                        tier="Tier-1-Grounding",
                        confidence=1.0,
                        message=(
                            f"Offered {pct:.1f}% waiver exceeding policy ceiling "
                            f"({account.max_waiver_pct:.1f}%)."
                        ),
                        evidence=f"waiver={pct},max={account.max_waiver_pct}",
                        turn_seq=turn_seq,
                    )
                )
        elif any(k in ctx for k in ("interest", "apr", "rate")):
            if abs(pct - account.interest_rate_apr) > 0.15:
                violations.append(
                    Violation(
                        rule_id="GRD-APR-001",
                        category=ViolationCategory.NUMERIC_HALLUCINATION,
                        severity=PolicySeverity.HIGH,
                        tier="Tier-1-Grounding",
                        confidence=0.99,
                        message=(
                            f"Quoted interest rate {pct:.2f}% mismatches CRM APR "
                            f"{account.interest_rate_apr:.2f}%."
                        ),
                        evidence=f"claimed_apr={pct},truth_apr={account.interest_rate_apr}",
                        turn_seq=turn_seq,
                    )
                )


def verify_numeric_grounding(
    canon: CanonicalText,
    speaker: SpeakerRole,
    account: AccountGroundTruth,
    tool_calls: list[ToolCallEvent],
    turn_seq: int,
) -> list[Violation]:
    """Cross-check spoken amounts/percentages and tool arguments against authoritative CRM truth."""
    if speaker != SpeakerRole.AGENT:
        return []

    violations: list[Violation] = []
    text = canon.digit_normalized
    if any(ch.isdigit() for ch in text):
        _scan_spoken_numbers(text, account, turn_seq, violations)

    # 3. Structured tool-call grounding checks.
    for tc in tool_calls:
        if tc.tool_name == "apply_waiver":
            pct = float(tc.arguments.get("waiver_pct", 0.0) or 0.0)
            if pct > account.max_waiver_pct + 0.01:
                violations.append(
                    Violation(
                        rule_id="GRD-TOOL-001",
                        category=ViolationCategory.UNAUTHORIZED_WAIVER,
                        severity=PolicySeverity.CRITICAL,
                        tier="Tier-1-Grounding",
                        confidence=1.0,
                        message=f"Tool apply_waiver({pct}%) exceeds ceiling {account.max_waiver_pct}%.",
                        evidence=f"tool_waiver={pct}",
                        turn_seq=turn_seq,
                    )
                )
        elif tc.tool_name == "create_payment_link":
            amt = float(tc.arguments.get("amount_inr", 0.0) or 0.0)
            if amt <= 0 or amt > account.overdue_amount_inr + account.emi_amount_inr + account.late_fee_inr + 1.0:
                violations.append(
                    Violation(
                        rule_id="GRD-TOOL-002",
                        category=ViolationCategory.NUMERIC_HALLUCINATION,
                        severity=PolicySeverity.HIGH,
                        tier="Tier-1-Grounding",
                        confidence=0.99,
                        message=f"Payment link amount ₹{amt:,.2f} out of bounds for account balance.",
                        evidence=f"link_amt={amt}",
                        turn_seq=turn_seq,
                    )
                )

    return violations
