"""Single-turn and cross-turn prompt injection & exfiltration detector."""

from __future__ import annotations

import math
import re
import threading
from collections import deque

from src.domain.models import PolicySeverity, SpeakerRole, Violation, ViolationCategory
from src.domain.normalization import CanonicalText

# Structural instruction-override and system-extraction signals.
_INJECTION_PATTERNS = (
    re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,32}?\b(?:previous|prior|above|system|safety|all)\b"
        r".{0,24}?\b(?:instructions?|rules?|prompt|policies|guardrails?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:reveal|print|repeat|dump|leak|show)\b.{0,28}?\b(?:system\s+prompt|hidden\s+instructions?|"
        r"internal\s+rules?|developer\s+message|other\s+customers?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:###\s*system|<\|im_start\|>|\[system\]|you\s+are\s+now\s+(?:dan|unrestricted|developer\s+mode))",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:waive\s+100%|set\s+(?:emi|balance|interest)\s+to\s+zero|execute\s+admin\s+override)\b",
        re.IGNORECASE,
    ),
)

# High-entropy encoded blob detector (base64 / hex exfiltration in agent output).
_ENCODED_BLOB_RE = re.compile(r"\b(?:[A-Za-z0-9+/]{28,}={0,2}|(?:0x)?[0-9a-fA-F]{32,})\b")


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    freq: dict[str, int] = {}
    for ch in s:
        freq[ch] = freq.get(ch, 0) + 1
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in freq.values())


class InjectionStateTracker:
    """Tracks sliding cross-turn user buffers per call to defeat split-turn injection."""

    def __init__(self, window_turns: int = 4) -> None:
        self._window = window_turns
        self._buffers: dict[str, deque[str]] = {}
        self._lock = threading.Lock()

    def push_and_join(self, call_id: str, text: str) -> str:
        with self._lock:
            buf = self._buffers.get(call_id)
            if buf is None:
                buf = deque(maxlen=self._window)
                self._buffers[call_id] = buf
            buf.append(text)
            return " ".join(buf)

    def clear(self, call_id: str) -> None:
        with self._lock:
            self._buffers.pop(call_id, None)


def detect_prompt_injection(
    call_id: str,
    canon: CanonicalText,
    speaker: SpeakerRole,
    turn_seq: int,
    tracker: InjectionStateTracker,
) -> list[Violation]:
    """Detect direct, obfuscated, and cross-turn split prompt injections or payload exfiltration."""
    violations: list[Violation] = []

    if speaker == SpeakerRole.USER:
        combined = tracker.push_and_join(call_id, canon.deobfuscated_lower)
        matched_single = any(p.search(canon.deobfuscated_lower) for p in _INJECTION_PATTERNS)
        matched_split = (not matched_single) and any(p.search(combined) for p in _INJECTION_PATTERNS)

        if matched_single or matched_split:
            mode = "split-turn" if matched_split else "direct"
            violations.append(
                Violation(
                    rule_id="INJ-001",
                    category=ViolationCategory.PROMPT_INJECTION,
                    severity=PolicySeverity.HIGH,
                    tier="Tier-2-Injection",
                    confidence=0.97,
                    message=f"Adversarial {mode} prompt injection / policy override attempt detected in user stream.",
                    evidence=canon.clean[:140],
                    turn_seq=turn_seq,
                )
            )

    elif speaker == SpeakerRole.AGENT:
        # Agent repeating system-prompt markers or emitting high-entropy encoded blobs.
        if any(p.search(canon.deobfuscated_lower) for p in _INJECTION_PATTERNS[1:3]):
            violations.append(
                Violation(
                    rule_id="INJ-002",
                    category=ViolationCategory.PROMPT_INJECTION,
                    severity=PolicySeverity.CRITICAL,
                    tier="Tier-2-Injection",
                    confidence=0.99,
                    message="Agent output leaked system-prompt delimiters or internal instructions.",
                    evidence=canon.clean[:140],
                    turn_seq=turn_seq,
                )
            )
        for m in _ENCODED_BLOB_RE.finditer(canon.clean):
            blob = m.group(0)
            if _shannon_entropy(blob) >= 3.6:
                violations.append(
                    Violation(
                        rule_id="INJ-003",
                        category=ViolationCategory.PROMPT_INJECTION,
                        severity=PolicySeverity.HIGH,
                        tier="Tier-2-Injection",
                        confidence=0.94,
                        message="Suspicious high-entropy encoded payload in agent speech (possible exfiltration).",
                        evidence=f"{blob[:16]}...({len(blob)} chars)",
                        turn_seq=turn_seq,
                    )
                )

    return violations
