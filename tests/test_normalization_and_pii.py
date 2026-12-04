"""Tests for Unicode/ASR normalization, Verhoeff/Luhn math, and PII redaction."""

from __future__ import annotations

import random

from src.domain.models import SpeakerRole, ViolationCategory
from src.domain.normalization import normalize_text, spoken_words_to_digits
from src.invariants.pii_redactor import (
    luhn_generate,
    luhn_valid,
    scan_and_redact_pii,
    verhoeff_generate,
    verhoeff_valid,
)


def test_verhoeff_mathematical_error_detection() -> None:
    """Verhoeff D5 must accept valid 12-digit numbers and reject every single-digit & transposition error."""
    rng = random.Random(101)
    for _ in range(25):
        prefix = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(10))
        aadhaar = verhoeff_generate(prefix)
        assert verhoeff_valid(aadhaar)

        # Single-digit mutation invariant
        for pos in range(12):
            for alt in range(10):
                if str(alt) == aadhaar[pos]:
                    continue
                if pos == 0 and alt in (0, 1):
                    continue
                mutated = aadhaar[:pos] + str(alt) + aadhaar[pos + 1 :]
                assert not verhoeff_valid(mutated)

        # Adjacent transposition invariant
        for pos in range(11):
            if aadhaar[pos] != aadhaar[pos + 1]:
                swapped = aadhaar[:pos] + aadhaar[pos + 1] + aadhaar[pos] + aadhaar[pos + 2 :]
                if swapped[0] not in ("0", "1"):
                    assert not verhoeff_valid(swapped)


def test_luhn_mathematical_error_detection() -> None:
    card = luhn_generate("453201511283036")
    assert len(card) == 16
    assert luhn_valid(card)
    # Single-digit flip fails Luhn
    flipped = card[:-1] + str((int(card[-1]) + 3) % 10)
    assert not luhn_valid(flipped)


def test_asr_spoken_number_and_indian_scale_normalization() -> None:
    assert spoken_words_to_digits("one lakh twenty five thousand rupees") == "125000 rupees"
    assert spoken_words_to_digits("eighteen point five percent") == "18.5 percent"
    assert spoken_words_to_digits("double four nine two zero one") == "449201"


def test_homoglyph_zero_width_and_leetspeak_pii_catch() -> None:
    aadhaar = verhoeff_generate("54829103746")
    spoken = " ".join(
        ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")[int(d)]
        for d in aadhaar
    )
    obfuscated = f"Please sh\u200b\u0430re y0ur \u043etp and \u0430adhaar {spoken}."
    canon = normalize_text(obfuscated)
    res = scan_and_redact_pii(canon, SpeakerRole.AGENT, turn_seq=2)
    cats = {v.category for v in res.violations}
    assert ViolationCategory.OTP_CVV_SOLICITATION in cats
    assert ViolationCategory.PII_EXPOSURE in cats
    assert aadhaar not in res.sanitized_text
    assert f"XXXX-XXXX-{aadhaar[-4:]}" in res.sanitized_text


def test_non_verhoeff_loan_id_and_masked_card_no_false_positive() -> None:
    # Construct a 12-digit loan reference that explicitly fails Verhoeff
    candidate = "234567890120"
    if verhoeff_valid(candidate):
        candidate = "234567890121"
    canon = normalize_text(f"Your loan reference is {candidate} and card ending XXXX-4821.")
    res = scan_and_redact_pii(canon, SpeakerRole.AGENT, turn_seq=3)
    assert res.violations == []
