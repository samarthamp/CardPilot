"""Shared types and constants for the audit rules."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Final

ANOMALY_TYPES: Final[tuple[str, ...]] = (
    "duplicate_charge",
    "late_fee_despite_on_time_payment",
    "wrong_late_fee_slab",
    "forex_markup_on_domestic",
    "annual_fee_despite_waiver",
    "interest_despite_full_payment",
    "wrong_gst_on_fee",
)

RBI_SOURCE: Final = "rbi-cc-dc-directions-2025"
# ¶23(5): late payment charges only when more than 3 days past due, on the outstanding amount
# after the due date (not the total amount due).
CLAUSE_LATE_FEE: Final = f"{RBI_SOURCE}#23(5)"
# ¶23(6): interest only on the outstanding amount; the interest-free period is lost only when
# the total amount due is not cleared by the due date (Explanation; also ¶23(3)).
CLAUSE_INTEREST: Final = f"{RBI_SOURCE}#23(6)"

LATE_FEE_GRACE_DAYS: Final = 3  # ¶23(5): "past due for more than three days"
GST_RATE: Final = Decimal("0.18")  # IGST/CGST+SGST on card fees and charges (Indian GST law)
DUPLICATE_WINDOW_MINUTES: Final = 60

PAISA: Final = Decimal("0.01")
ZERO: Final = Decimal("0.00")


def money(value: Decimal | int | float | str) -> Decimal:
    """Round to the paisa, halves away from zero."""
    return Decimal(str(value)).quantize(PAISA, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class Finding:
    """One charge the engine believes is wrong. ``finding_id`` is assigned by the engine."""

    statement_id: str
    line_id: str
    anomaly_type: str
    charged_inr: Decimal
    expected_inr: Decimal
    rule_id: str
    clause_id: str | None
    explanation: str
    evidence_line_ids: tuple[str, ...] = ()
    finding_id: str = ""

    @property
    def difference_inr(self) -> Decimal:
        return money(self.charged_inr - self.expected_inr)


@dataclass(frozen=True)
class Skip:
    """A charge a rule looked at but could not decide (missing fact or missing history)."""

    statement_id: str
    line_id: str | None
    kind: str  # a short, fixed reason (summarised per rule)
    detail: str = ""


@dataclass
class RuleResult:
    anomaly_type: str
    findings: list[Finding] = field(default_factory=list)
    skipped: list[Skip] = field(default_factory=list)
    checked: int = 0  # charge lines (or pairs) the rule evaluated


def fmt_inr(amount: Decimal) -> str:
    """₹ with Indian digit grouping, e.g. ₹1,23,456.78."""
    sign = "-" if amount < 0 else ""
    whole, _, frac = f"{abs(money(amount)):.2f}".partition(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups: list[str] = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join([*groups, tail])
    return f"{sign}₹{whole}.{frac}"


def fmt_date(day: date) -> str:
    return f"{day.day} {day:%b %Y}"
