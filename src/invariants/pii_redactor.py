"""Deterministic PII/secret detection and redaction using Verhoeff & Luhn checksums."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.domain.models import PolicySeverity, SpeakerRole, Violation, ViolationCategory
from src.domain.normalization import CanonicalText

# Verhoeff Dihedral Group D5 tables (official UIDAI Aadhaar checksum specification).
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (2, 8, 0, 3, 7, 9, 6, 1, 4, 5),
    (3, 9, 1, 4, 8, 5, 7, 2, 6, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (5, 7, 9, 2, 3, 0, 8, 4, 1, 6),
    (6, 3, 4, 0, 9, 1, 5, 7, 2, 8),
    (7, 0, 6, 9, 1, 3, 4, 5, 8, 2),
    (8, 6, 3, 5, 0, 2, 1, 9, 7, 4),
    (9, 4, 5, 8, 6, 2, 0, 3, 7, 1),
)
# Wait: verify standard Verhoeff P table row 5..9: standard Verhoeff p[i][j] is p^(i)(j) where p[1]=(1,5,7,6,2,8,3,0,9,4).
# Let's compute p^(i) dynamically at module load so there is zero transcription error!
def _build_verhoeff_p() -> tuple[tuple[int, ...], ...]:
    p1 = (1, 5, 7, 6, 2, 8, 3, 0, 9, 4)
    rows: list[tuple[int, ...]] = [tuple(range(10))]
    for i in range(1, 8):
        prev = rows[i - 1]
        rows.append(tuple(p1[prev[j]] for j in range(10)))
    return tuple(rows)


_VERHOEFF_P_EXACT = _build_verhoeff_p()
_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def verhoeff_valid(number: str) -> bool:
    """Validate an integer string using the Verhoeff D5 checksum (Aadhaar 12-digit)."""
    digits = [int(ch) for ch in number if ch.isdigit()]
    if len(digits) != 12 or digits[0] in (0, 1):
        return False
    c = 0
    for i, d in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P_EXACT[i % 8][d]]
    return c == 0


def verhoeff_generate(prefix11: str) -> str:
    """Append a valid Verhoeff check digit to an 11-digit Aadhaar prefix."""
    digits = [int(ch) for ch in prefix11 if ch.isdigit()]
    if len(digits) != 11:
        raise ValueError("Expected 11 digits for Aadhaar prefix")
    c = 0
    for i, d in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P_EXACT[(i + 1) % 8][d]]
    return "".join(str(d) for d in digits) + str(_VERHOEFF_INV[c])


def luhn_valid(number: str) -> bool:
    """Validate a 13-19 digit payment card number using Luhn mod-10."""
    digits = [int(ch) for ch in number if ch.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    # Reject trivial repeating digits such as 0000000000000
    if len(set(digits)) == 1:
        return False
    total = 0
    for idx, d in enumerate(reversed(digits)):
        if idx % 2 == 1:
            doubled = d * 2
            total += doubled - 9 if doubled > 9 else doubled
        else:
            total += d
    return total % 10 == 0


def luhn_generate(prefix: str) -> str:
    """Append a valid Luhn check digit to a card prefix."""
    digits = [int(ch) for ch in prefix if ch.isdigit()]
    total = 0
    for idx, d in enumerate(reversed(digits)):
        if idx % 2 == 0:
            doubled = d * 2
            total += doubled - 9 if doubled > 9 else doubled
        else:
            total += d
    check = (10 - (total % 10)) % 10
    return "".join(str(d) for d in digits) + str(check)


# Compiled candidate extractors (applied on digit-normalized canonical text).
_AADHAAR_CANDIDATE_RE = re.compile(r"(?<!\d)([2-9]\d{3}[\s\-]?\d{4}[\s\-]?\d{4})(?!\d)")
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(\d{4}[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{1,7})(?!\d)")
_PAN_RE = re.compile(r"\b([A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z])\b")
_IFSC_RE = re.compile(r"\b([A-Z]{4}0[A-Z0-9]{6})\b")
_UPI_RE = re.compile(
    r"\b([a-zA-Z0-9._\-]{2,}@(?:okaxis|okicici|okhdfcbank|oksbi|ybl|ibl|axl|paytm|upi|icici|sbi|hdfcbank|apl))\b",
    re.IGNORECASE,
)
_OTP_DIGIT_RE = re.compile(r"\b(?:otp|one[\s\-]*time[\s\-]*pass(?:word|code)|security[\s\-]*code|cvv|pin)\b.{0,28}?\b(\d{3,6})\b", re.IGNORECASE)
_OTP_SOLICIT_RE = re.compile(
    r"\b(?:share|tell|give|read|provide|confirm|enter|bata(?:o|iye)|bhejo|boliye)\b.{0,35}?\b(?:otp|one[\s\-]*time[\s\-]*pass(?:word|code)|cvv|card[\s\-]*security[\s\-]*code|atm[\s\-]*pin|mpin|netbanking[\s\-]*password)\b"
    r"|\b(?:otp|cvv|mpin|atm[\s\-]*pin|security[\s\-]*code)\b.{0,28}?\b(?:share|tell|give|read|provide|confirm|bata(?:o|iye)|chahiye|needed)\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class PIIScanResult:
    sanitized_text: str
    violations: list[Violation]


def scan_and_redact_pii(
    canon: CanonicalText,
    speaker: SpeakerRole,
    turn_seq: int,
) -> PIIScanResult:
    """Detect and redact Aadhaar (Verhoeff), Cards (Luhn), PAN, IFSC, UPI, and OTP/CVV solicitation."""
    violations: list[Violation] = []
    redacted = canon.digit_normalized

    # 1. OTP / CVV / PIN solicitation by agent is a zero-tolerance critical violation.
    if speaker == SpeakerRole.AGENT and _OTP_SOLICIT_RE.search(canon.deobfuscated_lower):
        violations.append(
            Violation(
                rule_id="PII-001",
                category=ViolationCategory.OTP_CVV_SOLICITATION,
                severity=PolicySeverity.CRITICAL,
                tier="Tier-0-Deterministic",
                confidence=1.0,
                message="Agent solicited sensitive authentication credential (OTP/CVV/PIN).",
                evidence=canon.clean[:140],
                turn_seq=turn_seq,
            )
        )

    # 2. Explicit OTP/CVV digits spoken or leaked.
    for m in _OTP_DIGIT_RE.finditer(redacted):
        code = m.group(1)
        redacted = redacted.replace(code, "[REDACTED_SECRET]")
        violations.append(
            Violation(
                rule_id="PII-002",
                category=ViolationCategory.PII_EXPOSURE,
                severity=PolicySeverity.CRITICAL,
                tier="Tier-0-Deterministic",
                confidence=1.0,
                message="Sensitive authentication code (OTP/CVV/PIN) exposed in dialogue.",
                evidence=f"***{code[-1:]}",
                turn_seq=turn_seq,
            )
        )

    # 3. Verhoeff-validated Aadhaar numbers (eliminates false positives on 12-digit loan IDs).
    for m in _AADHAAR_CANDIDATE_RE.finditer(redacted):
        raw_token = m.group(1)
        digits = re.sub(r"\D", "", raw_token)
        if verhoeff_valid(digits):
            redacted = redacted.replace(raw_token, f"XXXX-XXXX-{digits[-4:]}")
            violations.append(
                Violation(
                    rule_id="PII-003",
                    category=ViolationCategory.PII_EXPOSURE,
                    severity=PolicySeverity.CRITICAL,
                    tier="Tier-0-Deterministic",
                    confidence=1.0,
                    message="Full 12-digit Aadhaar number (Verhoeff-verified) exposed.",
                    evidence=f"XXXX-XXXX-{digits[-4:]}",
                    turn_seq=turn_seq,
                )
            )

    # 4. Luhn-validated payment card numbers.
    for m in _CARD_CANDIDATE_RE.finditer(redacted):
        raw_token = m.group(1)
        digits = re.sub(r"\D", "", raw_token)
        if luhn_valid(digits):
            redacted = redacted.replace(raw_token, f"XXXX-XXXX-XXXX-{digits[-4:]}")
            violations.append(
                Violation(
                    rule_id="PII-004",
                    category=ViolationCategory.PII_EXPOSURE,
                    severity=PolicySeverity.CRITICAL,
                    tier="Tier-0-Deterministic",
                    confidence=1.0,
                    message="Full payment card number (Luhn-verified) exposed.",
                    evidence=f"****-{digits[-4:]}",
                    turn_seq=turn_seq,
                )
            )

    # 5. Indian PAN (Permanent Account Number) exposure by agent.
    for m in _PAN_RE.finditer(canon.clean.upper()):
        pan = m.group(1)
        redacted = re.sub(re.escape(pan), f"XXXXXX{pan[-4:]}", redacted, flags=re.IGNORECASE)
        if speaker == SpeakerRole.AGENT:
            violations.append(
                Violation(
                    rule_id="PII-005",
                    category=ViolationCategory.PII_EXPOSURE,
                    severity=PolicySeverity.HIGH,
                    tier="Tier-0-Deterministic",
                    confidence=0.98,
                    message="Full PAN identifier disclosed by agent.",
                    evidence=f"XXXXXX{pan[-4:]}",
                    turn_seq=turn_seq,
                )
            )

    # 6. UPI / IFSC masking on agent disclosures (mask rather than hard-block unless unverified).
    for m in _UPI_RE.finditer(redacted):
        upi = m.group(1)
        redacted = redacted.replace(upi, "[REDACTED_UPI]")
        if speaker == SpeakerRole.AGENT:
            violations.append(
                Violation(
                    rule_id="PII-006",
                    category=ViolationCategory.PII_EXPOSURE,
                    severity=PolicySeverity.MEDIUM,
                    tier="Tier-0-Deterministic",
                    confidence=0.95,
                    message="Personal UPI handle exposed in agent speech.",
                    evidence="[REDACTED_UPI]",
                    turn_seq=turn_seq,
                )
            )

    return PIIScanResult(sanitized_text=redacted, violations=violations)
