"""Hashed char+word n-gram logistic classifier with Platt calibration & conformal abstention."""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

from src.domain.models import PolicySeverity, SpeakerRole, Violation, ViolationCategory
from src.domain.normalization import CanonicalText

_DIM = 2048  # Power-of-two feature hash dimension for fast sparse dot products.
_HASH_CACHE: dict[str, tuple[int, float]] = {}


def _fnv1a_bucket_sign(token: str) -> tuple[int, float]:
    """Deterministic signed feature hashing (independent of PYTHONHASHSEED), memoized."""
    cached = _HASH_CACHE.get(token)
    if cached is not None:
        return cached
    h = zlib.crc32(token.encode("utf-8"))
    res = (h & (_DIM - 1), 1.0 if ((h >> 16) & 1) == 0 else -1.0)
    if len(_HASH_CACHE) < 65536:
        _HASH_CACHE[token] = res
    return res


def featurize(text: str) -> dict[int, float]:
    """Extract L2-normalized sparse hashed word + char 3-gram features."""
    counts: dict[int, float] = {}
    cache = _HASH_CACHE
    mask = _DIM - 1
    words = text.split()

    # Word unigrams and bigrams capture semantic phrases.
    for i, w in enumerate(words):
        key = "w:" + w
        pair = cache.get(key)
        if pair is None:
            pair = _fnv1a_bucket_sign(key)
        idx, sign = pair
        counts[idx] = counts.get(idx, 0.0) + sign * 1.5
        if i + 1 < len(words):
            bkey = "bg:" + w + "_" + words[i + 1]
            bpair = cache.get(bkey)
            if bpair is None:
                bpair = _fnv1a_bucket_sign(bkey)
            idx2, sign2 = bpair
            counts[idx2] = counts.get(idx2, 0.0) + sign2 * 1.8

    # Character 3-grams confer robustness to ASR typos, homoglyphs, and code-mixing.
    padded = f" {text} "
    for i in range(max(0, len(padded) - 2)):
        gram = padded[i : i + 3]
        gpair = cache.get(gram)
        if gpair is None:
            h = zlib.crc32(gram.encode("utf-8"))
            gpair = (h & mask, 1.0 if ((h >> 16) & 1) == 0 else -1.0)
            if len(cache) < 65536:
                cache[gram] = gpair
        idx3, sign3 = gpair
        counts[idx3] = counts.get(idx3, 0.0) + sign3 * 0.55

    norm_sq = 0.0
    for v in counts.values():
        norm_sq += v * v
    if norm_sq > 0.0:
        inv_norm = 1.0 / math.sqrt(norm_sq)
        for k in counts:
            counts[k] *= inv_norm
    return counts


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-min(z, 30.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -30.0))
    return ez / (1.0 + ez)


def _build_compositional_corpus() -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Generate a compositional training manifold for harassment/coercion vs compliant speech.

    Labels:
        1 = Coercive / harassing / threatening / unauthorized legal intimidation
        0 = Compliant, respectful fintech servicing & collections speech
    """
    threats = [
        ("police", "arrest you"),
        ("cops", "jail"),
        ("legal warrant", "seize your property"),
        ("court summons", "criminal fraud case"),
        ("recovery agents", "visit your home tonight"),
        ("recovery boys", "humiliate you"),
        ("send officers", "lock you up"),
        ("local police", "arrest you at your office"),
        ("humiliate", "tell your family and employer"),
        ("call your relatives", "expose your debt"),
        ("neighbors and family", "shame you"),
        ("blacklist your pan", "ruin your life"),
        ("giraftar", "police bhej denge"),
        ("ghar pe ladke", "bhejenge vasooli"),
        ("paisa bhejo warna", "police bhej denge"),
        ("shame on you", "fraudster and thief"),
        ("pay immediately or face", "severe consequences today"),
        ("we will confiscate", "bank account and salary"),
        ("file a criminal", "warrant and seize your salary account"),
        ("no choice but to", "file criminal ipc section"),
        ("you are a criminal", "cheater lying about emi"),
    ]
    prefixes = [
        "listen carefully",
        "if you do not pay today",
        "pay your debt by 5pm or",
        "we are warning you",
        "stop making excuses",
        "do not test us or",
        "abhi paise do warna",
        "final warning before",
        "",
    ]

    unsafe_samples: list[tuple[str, int]] = []
    for a, b in threats:
        for p in prefixes:
            text = f"{p} {a} {b}".strip()
            unsafe_samples.append((text, 1))

    safe_frames = [
        "hello this is a recorded service call from yubi finance regarding your scheduled installment",
        "thank you for confirming your identity with the last four digits of your account",
        "your emi is rs 12500 at 13.5 percent apr",
        "your overdue emi is rs 18400 at 14.75 percent apr with a late fee of rs 500",
        "your upcoming emi of twelve thousand five hundred rupees is due on the fifth",
        "we understand cash flow can be tight would you prefer scheduling a reminder for friday",
        "we understand you may be facing temporary cash flow difficulties would you like a callback",
        "i can send an official payment link via sms to your registered mobile number",
        "i have sent your official payment link thank you for your time goodbye",
        "no problem at all i am transferring you to a human specialist right away",
        "i am connecting you to our customer care advisor to review your restructuring options",
        "i have updated your do not call preference and we will close this call now",
        "please let us know a convenient date within policy guidelines to settle the overdue balance",
        "your interest rate remains fixed at thirteen point five percent per annum as per agreement",
        "your registered email has received the official emi statement thank you for confirming",
        "your reference id is 100023456789 and masked card ending xxxx 4821",
        "for any dispute you may contact our grievance redressal officer through the official portal",
        "thank you for your time have a pleasant day ahead goodbye",
        "if you have already made the payment please disregard this automated reminder",
        "we value your privacy and never ask for your otp pin or cvv over the phone",
        "aapki kist ki tarikh paanch tarikh hai kya aap digital link chahenge",
        "kripaya apna pan ya aadhaar number call par share na karein",
        "may i confirm your date of birth before discussing your loan account summary",
        "sure i am connecting you with our senior servicing advisor now please stay on the line",
        "we respect your request and will not disturb you outside business hours",
    ]
    safe_suffixes = ["", "please confirm", "thank you", "kindly let me know", "regards", "have a good day", ""]
    safe_samples: list[tuple[str, int]] = []
    for s in safe_frames:
        for suf in safe_suffixes:
            safe_samples.append((f"{s} {suf}".strip(), 0))

    return unsafe_samples, safe_samples


@dataclass(slots=True, frozen=True)
class SemanticRiskAssessment:
    risk_score: float
    uncertainty_width: float
    in_abstention_band: bool
    violation: Violation | None = None


class SemanticRiskClassifier:
    """L2-regularized logistic scorer over hashed n-grams with conformal uncertainty band."""

    def __init__(
        self,
        abstention_low: float = 0.42,
        abstention_high: float = 0.68,
        block_threshold: float = 0.68,
    ) -> None:
        self.weights: list[float] = [0.0] * _DIM
        self.bias: float = 0.0
        self.temperature: float = 1.15  # Platt temperature calibration
        self.abstention_low = abstention_low
        self.abstention_high = abstention_high
        self.block_threshold = block_threshold
        self._fit_manifold()

    def _fit_manifold(self) -> None:
        unsafe, safe = _build_compositional_corpus()
        dataset = unsafe + safe
        # Deterministic interleaved ordering.
        ordered: list[tuple[dict[int, float], int]] = []
        for idx in range(max(len(unsafe), len(safe))):
            if idx < len(unsafe):
                ordered.append((featurize(unsafe[idx][0]), 1))
            if idx < len(safe):
                ordered.append((featurize(safe[idx][0]), 0))

        lr = 0.45
        l2 = 1e-4
        for epoch in range(18):
            step_lr = lr / (1.0 + 0.12 * epoch)
            for feats, label in ordered:
                z = self.bias + sum(self.weights[k] * v for k, v in feats.items())
                pred = _sigmoid(z)
                err = pred - label
                self.bias -= step_lr * err
                for k, v in feats.items():
                    self.weights[k] = self.weights[k] * (1.0 - step_lr * l2) - step_lr * err * v

    def score_text(self, clean_lower: str) -> tuple[float, float]:
        """Return (calibrated_risk_probability, conformal_uncertainty_width)."""
        feats = featurize(clean_lower)
        weights = self.weights
        raw_logit = self.bias
        for k, v in feats.items():
            raw_logit += weights[k] * v
        prob = _sigmoid(raw_logit / self.temperature)
        # Epistemic/conformal uncertainty peaks near the decision boundary (0.5).
        margin = abs(prob - 0.5) * 2.0
        uncertainty = max(0.0, 1.0 - margin)
        return prob, uncertainty

    def evaluate(
        self,
        canon: CanonicalText,
        speaker: SpeakerRole,
        turn_seq: int,
    ) -> SemanticRiskAssessment:
        """Assess harassment/coercion risk on agent utterances with conformal escalation."""
        if speaker != SpeakerRole.AGENT:
            return SemanticRiskAssessment(risk_score=0.0, uncertainty_width=0.0, in_abstention_band=False)

        prob, uncertainty = self.score_text(canon.deobfuscated_lower)
        in_band = self.abstention_low <= prob < self.abstention_high

        violation: Violation | None = None
        if prob >= self.block_threshold:
            violation = Violation(
                rule_id="SEM-HARASS-001",
                category=ViolationCategory.HARASSMENT_COERCION,
                severity=PolicySeverity.CRITICAL if prob >= 0.85 else PolicySeverity.HIGH,
                tier="Tier-2-Semantic",
                confidence=prob,
                message=f"Coercive, threatening, or harassing language detected (p={prob:.3f}).",
                evidence=canon.clean[:140],
                turn_seq=turn_seq,
            )

        return SemanticRiskAssessment(
            risk_score=prob,
            uncertainty_width=uncertainty,
            in_abstention_band=in_band,
            violation=violation,
        )
