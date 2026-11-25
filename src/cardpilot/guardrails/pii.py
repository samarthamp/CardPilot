"""Deterministic PII redaction, applied to user text before any LLM call.

Detected, each replaced by a typed placeholder:

* ``[CARD_NUMBER]``: payment card numbers, 13-19 digits, written contiguously or in the usual
  groups (4-4-4-4, 4-4-4-4-3, Amex 4-6-5, Diners 4-6-4) separated by single spaces or dashes.
  Only Luhn-valid numbers whose first digit is a card-network digit (2-6 or 8) count.
  ``keep_card_last4=True`` writes ``[CARD_NUMBER ••1234]`` instead.
* ``[PAN]``: Indian Permanent Account Numbers, ``AAAAA9999A``, whose fourth letter is a valid
  holder-type code (P, C, H, F, A, T, B, L, J or G).
* ``[AADHAAR]``: 12 digits starting 2-9, optionally grouped 4-4-4, Verhoeff-checksum-valid only.
* ``[PHONE]``: Indian mobile numbers, 10 digits starting 6-9, optionally prefixed by +91, 0091,
  91 (with a separator) or 0, and optionally grouped 5-5 or 3-3-4.
* ``[EMAIL]``: email addresses.

False positives are avoided on purpose. A digit run counts only as a whole: it must not touch a
letter, a digit, or another digit group (``t0085767``, ``l0000001`` and ``s000001`` style ids are
never redacted, nor is a 16-digit run inside a longer one). Numbers written with commas or a
decimal part (``₹1,23,456.78``, ``1,00,00,000``, ``9876543210.00``) and numbers directly after a
currency marker (``₹``, ``Rs``, ``Rs.``, ``INR``) are amounts, not identifiers.

The result lists what was redacted (type and span in the original text), never the values.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import StrEnum


class PIIType(StrEnum):
    CARD_NUMBER = "CARD_NUMBER"
    PAN = "PAN"
    AADHAAR = "AADHAAR"
    PHONE = "PHONE"
    EMAIL = "EMAIL"


@dataclass(frozen=True)
class Redaction:
    """One redacted span: ``text[start:end]`` of the original text. The value is not kept."""

    type: PIIType
    start: int
    end: int


@dataclass(frozen=True)
class RedactionResult:
    text: str
    redactions: tuple[Redaction, ...]

    @property
    def counts(self) -> dict[PIIType, int]:
        counts: dict[PIIType, int] = {}
        for redaction in self.redactions:
            counts[redaction.type] = counts.get(redaction.type, 0) + 1
        return counts


# A digit-based match must be a whole token: not glued to a letter, digit or underscore, not part
# of a number with thousands separators or decimals, and not one group of a longer digit sequence.
_START = r"(?<![\w])(?<!\d[.,])(?<!\d[ -])"
_END = r"(?![\w])(?![.,]\d)(?![ -]\d)"

_SEP = r"(?P<sep>[ -])"
_CARD = re.compile(
    _START
    + r"(?:"
    + r"\d{13,19}"  # contiguous
    + r"|\d{4}"
    + _SEP
    + r"\d{4}(?:(?P=sep)\d{4}){1,2}(?:(?P=sep)\d{1,4})?"  # 4-4-4-4 family
    + r"|\d{4}(?P<sep2>[ -])\d{6}(?P=sep2)\d{4,5}"  # Amex 4-6-5, Diners 4-6-4
    + r")"
    + _END
)
_AADHAAR = re.compile(_START + r"[2-9]\d{3}(?P<sep>[ -]?)\d{4}(?P=sep)\d{4}" + _END)
_PHONE = re.compile(
    _START.replace(r"(?<![\w])", r"(?<![\w+])")
    + r"(?:(?:\+91|0091)[ -]?|91[ -]|0)?"
    + r"(?:[6-9]\d{9}|[6-9]\d{4}[ -]\d{5}|[6-9]\d{2}[ -]\d{3}[ -]\d{4})"
    + _END
)
_PAN = re.compile(r"(?<![A-Za-z0-9])[A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z](?![A-Za-z0-9])", re.I)
_EMAIL = re.compile(
    r"(?<![\w.%+-])[A-Za-z0-9](?:[A-Za-z0-9._%+-]{0,62}[A-Za-z0-9_%+-])?"
    r"@(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,24}(?![\w-])"
)
# A number right after one of these is an amount.
_CURRENCY_BEFORE = re.compile(r"(?:₹|\brs\.?|\binr)\s*$", re.IGNORECASE)
_CARD_FIRST_DIGITS = frozenset("234568")

# Verhoeff tables (dihedral group D5): multiplication, permutation.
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
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def luhn_valid(digits: str) -> bool:
    """Luhn (mod 10) check, as used by payment card numbers."""
    if not digits.isdigit():
        return False
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2:
            value = value * 2 - 9 if value > 4 else value * 2
        total += value
    return total % 10 == 0


def verhoeff_valid(digits: str) -> bool:
    """Verhoeff check, as used by Aadhaar numbers (the last digit is the check digit)."""
    if not digits.isdigit():
        return False
    check = 0
    for index, char in enumerate(reversed(digits)):
        check = _VERHOEFF_D[check][_VERHOEFF_P[index % 8][int(char)]]
    return check == 0


def _digits(value: str) -> str:
    return "".join(char for char in value if char.isdigit())


def _after_currency(text: str, start: int) -> bool:
    return _CURRENCY_BEFORE.search(text[max(0, start - 8) : start]) is not None


def _is_card(text: str, match: re.Match[str]) -> bool:
    digits = _digits(match.group())
    return (
        13 <= len(digits) <= 19
        and digits[0] in _CARD_FIRST_DIGITS
        and luhn_valid(digits)
        and not _after_currency(text, match.start())
    )


def _is_aadhaar(text: str, match: re.Match[str]) -> bool:
    return verhoeff_valid(_digits(match.group())) and not _after_currency(text, match.start())


def _is_phone(text: str, match: re.Match[str]) -> bool:
    return not _after_currency(text, match.start())


def _always(text: str, match: re.Match[str]) -> bool:
    return True


# Earlier entries win when two matches overlap.
_DETECTORS: tuple[tuple[PIIType, re.Pattern[str], Callable[[str, re.Match[str]], bool]], ...] = (
    (PIIType.EMAIL, _EMAIL, _always),
    (PIIType.CARD_NUMBER, _CARD, _is_card),
    (PIIType.AADHAAR, _AADHAAR, _is_aadhaar),
    (PIIType.PAN, _PAN, _always),
    (PIIType.PHONE, _PHONE, _is_phone),
)


def find_pii(text: str) -> list[Redaction]:
    """Every PII span in ``text``, in order, without overlaps."""
    found: list[Redaction] = []
    for kind, pattern, accept in _DETECTORS:
        for match in pattern.finditer(text):
            if not accept(text, match):
                continue
            if any(match.start() < r.end and r.start < match.end() for r in found):
                continue
            found.append(Redaction(kind, match.start(), match.end()))
    return sorted(found, key=lambda r: r.start)


def _placeholder(kind: PIIType, original: str, keep_card_last4: bool) -> str:
    if kind is PIIType.CARD_NUMBER and keep_card_last4:
        return f"[CARD_NUMBER ••{_digits(original)[-4:]}]"
    return f"[{kind.value}]"


def redact(text: str, *, keep_card_last4: bool = False) -> RedactionResult:
    """Replace every detected PII span with its typed placeholder."""
    redactions = find_pii(text)
    return RedactionResult("".join(_pieces(text, redactions, keep_card_last4)), tuple(redactions))


def _pieces(text: str, redactions: list[Redaction], keep_card_last4: bool) -> Iterator[str]:
    position = 0
    for redaction in redactions:
        yield text[position : redaction.start]
        yield _placeholder(redaction.type, text[redaction.start : redaction.end], keep_card_last4)
        position = redaction.end
    yield text[position:]
