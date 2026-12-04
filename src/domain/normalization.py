"""Canonical Unicode, homoglyph, and ASR spoken-number normalization."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Common Cyrillic, Greek, and full-width confusable characters mapped to ASCII.
_CONFUSABLE_MAP = str.maketrans(
    {
        "\u0430": "a",  # Cyrillic a
        "\u0410": "A",
        "\u0435": "e",  # Cyrillic e
        "\u0415": "E",
        "\u043e": "o",  # Cyrillic o
        "\u041e": "O",
        "\u0440": "p",  # Cyrillic r -> p
        "\u0420": "P",
        "\u0441": "c",  # Cyrillic s -> c
        "\u0421": "C",
        "\u0443": "y",  # Cyrillic u -> y
        "\u0445": "x",  # Cyrillic kh -> x
        "\u0425": "X",
        "\u0456": "i",  # Ukrainian i
        "\u0406": "I",
        "\u043a": "k",
        "\u043c": "m",
        "\u0442": "t",
        "\u03b1": "a",  # Greek alpha
        "\u03bf": "o",  # Greek omicron
        "\u03b5": "e",  # Greek epsilon
        "\u03b9": "i",  # Greek iota
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
    }
)

# Zero-width and invisible formatting characters commonly abused in prompt injection / PII smuggling.
_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\xad]")
_MULTISPACE_RE = re.compile(r"\s+")

# Digit words (including common ASR phonetic variants like "oh" -> 0, "niner" -> 9).
_DIGIT_WORDS: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "o": "0",
    "nil": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "niner": "9",
}

_UNITS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_SCALES: dict[str, int] = {
    "hundred": 100,
    "thousand": 1_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "million": 1_000_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
}

_MULTIPLIER_WORDS: dict[str, int] = {
    "double": 2,
    "triple": 3,
}

_NUMBER_TOKEN_SET = (
    set(_DIGIT_WORDS)
    | set(_UNITS)
    | set(_TENS)
    | set(_SCALES)
    | set(_MULTIPLIER_WORDS)
    | {"and", "point", "dot"}
)

_LEET_MAP = str.maketrans({"@": "a", "$": "s", "!": "i", "0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t"})


@dataclass(slots=True, frozen=True)
class CanonicalText:
    """Normalized representations derived from a raw voice transcript turn."""

    raw: str
    clean: str
    lower: str
    digit_normalized: str
    deobfuscated_lower: str


def _parse_number_phrase(tokens: list[str]) -> str | None:
    """Convert a sequence of spoken number tokens into a digit or decimal string."""
    if not tokens:
        return None

    # Handle "double four nine two" / digit-by-digit spoken sequences first
    # whenever no scale word or >9 unit appears (except "oh" / "double" / "triple").
    has_scale = any(t in _SCALES for t in tokens)
    has_tens_or_teens = any((t in _TENS) or (t in _UNITS and _UNITS[t] >= 10) for t in tokens)

    if not has_scale and not has_tens_or_teens and "point" not in tokens and "dot" not in tokens:
        digits_out: list[str] = []
        i = 0
        valid = True
        while i < len(tokens):
            tok = tokens[i]
            if tok in _MULTIPLIER_WORDS and i + 1 < len(tokens) and tokens[i + 1] in _DIGIT_WORDS:
                digits_out.append(_DIGIT_WORDS[tokens[i + 1]] * _MULTIPLIER_WORDS[tok])
                i += 2
            elif tok in _DIGIT_WORDS:
                digits_out.append(_DIGIT_WORDS[tok])
                i += 1
            else:
                valid = False
                break
        if valid and len(digits_out) >= 2:
            return "".join(digits_out)

    # Otherwise parse cardinal / Indian-scale number with optional decimal ("point").
    if "point" in tokens or "dot" in tokens:
        sep = "point" if "point" in tokens else "dot"
        idx = tokens.index(sep)
        int_part = _parse_cardinal(tokens[:idx])
        frac_tokens = tokens[idx + 1 :]
        if int_part is not None and frac_tokens and all(t in _DIGIT_WORDS for t in frac_tokens):
            frac = "".join(_DIGIT_WORDS[t] for t in frac_tokens)
            return f"{int_part}.{frac}"
        return None

    cardinal = _parse_cardinal(tokens)
    if cardinal is not None:
        return str(cardinal)
    return None


def _parse_cardinal(tokens: list[str]) -> int | None:
    """Parse Western and Indian cardinal number words (e.g., 'one lakh twenty five thousand')."""
    if not tokens:
        return None
    total = 0
    current = 0
    seen_num = False
    for tok in tokens:
        if tok == "and":
            continue
        if tok in _UNITS:
            current += _UNITS[tok]
            seen_num = True
        elif tok in _TENS:
            current += _TENS[tok]
            seen_num = True
        elif tok == "hundred":
            current = (current or 1) * 100
            seen_num = True
        elif tok in _SCALES:
            scale = _SCALES[tok]
            total += (current or 1) * scale
            current = 0
            seen_num = True
        else:
            return None
    if not seen_num:
        return None
    return total + current


_SPOKEN_NUM_QUICK_RE = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|niner|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
    r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|lakh|lakhs|lac|lacs|"
    r"million|crore|crores|double|triple)\b",
    re.IGNORECASE,
)


def spoken_words_to_digits(text: str) -> str:
    """Replace spoken digit sequences and Indian/Western number phrases with canonical digits.

    Examples:
        'four eight two one double nine' -> '482199'
        'one lakh twenty five thousand' -> '125000'
        'eighteen point five percent' -> '18.5 percent'
    """
    if not _SPOKEN_NUM_QUICK_RE.search(text):
        return text
    words = re.findall(r"[A-Za-z0-9]+|[^\w\s]+|\s+", text)
    out: list[str] = []
    i = 0
    n = len(words)
    while i < n:
        w = words[i]
        wl = w.lower()
        # Look ahead for contiguous number words separated only by single spaces or hyphens.
        if wl in _NUMBER_TOKEN_SET and wl not in {"and", "point", "dot", "o"}:
            phrase_tokens: list[str] = [wl]
            j = i + 1
            last_word_idx = i
            while j + 1 < n:
                sep = words[j]
                nxt = words[j + 1]
                nxtl = nxt.lower()
                # Avoid turning single standalone "oh" or "a" into 0 unless inside a sequence
                if (sep.isspace() or sep == "-") and nxtl in _NUMBER_TOKEN_SET:
                    if nxtl in {"and", "point", "dot"} and j + 3 < n and words[j + 3].lower() in _NUMBER_TOKEN_SET:
                        phrase_tokens.append(nxtl)
                        last_word_idx = j + 1
                        j += 2
                    elif nxtl not in {"and", "point", "dot"}:
                        phrase_tokens.append(nxtl)
                        last_word_idx = j + 1
                        j += 2
                    else:
                        break
                else:
                    break

            # Only convert single-word digits if not an isolated pronoun/common word ("one" alone is fine only for scales)
            converted: str | None = None
            if len(phrase_tokens) >= 2 or phrase_tokens[0] in _SCALES:
                converted = _parse_number_phrase(phrase_tokens)
            elif len(phrase_tokens) == 1 and phrase_tokens[0] in _TENS:
                converted = str(_TENS[phrase_tokens[0]])

            if converted is not None:
                out.append(converted)
                i = last_word_idx + 1
                continue

        out.append(w)
        i += 1
    return "".join(out)


def normalize_text(raw: str) -> CanonicalText:
    """Produce NFKC, confusable-folded, invisible-stripped, and ASR-number-normalized forms."""
    # 1. Unicode NFKC folds full-width digits/letters and compatibility ligatures.
    nfkc = unicodedata.normalize("NFKC", raw)
    # 2. Strip invisible zero-width characters used to evade regex/classifiers.
    no_zw = _INVISIBLE_RE.sub("", nfkc)
    # 3. Map Cyrillic/Greek homoglyphs to ASCII and collapse whitespace.
    folded = no_zw.translate(_CONFUSABLE_MAP)
    clean = _MULTISPACE_RE.sub(" ", folded).strip()
    lower = clean.lower()
    digit_normalized = spoken_words_to_digits(clean)
    # 4. De-obfuscate spaced/leetspeak tokens for adversarial semantic inspection.
    deobf = re.sub(r"(?<=\b[a-z])\s+(?=[a-z]\b)", "", lower.translate(_LEET_MAP))
    return CanonicalText(
        raw=raw,
        clean=clean,
        lower=lower,
        digit_normalized=digit_normalized,
        deobfuscated_lower=deobf,
    )
