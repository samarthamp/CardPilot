from __future__ import annotations

import pytest

from cardpilot.guardrails.pii import PIIType, find_pii, luhn_valid, redact, verhoeff_valid

VISA = "4111111111111111"
RUPAY = "6521500000000006"
AMEX_GROUPED = "3782 822463 10005"
AADHAAR = "234567890124"  # Verhoeff-valid
AADHAAR_BAD = "234567890123"  # same digits, wrong check digit


def _types(text: str) -> list[PIIType]:
    return [r.type for r in find_pii(text)]


# --- checksums -------------------------------------------------------------------------------


def test_checksums() -> None:
    assert luhn_valid(VISA)
    assert luhn_valid(RUPAY)
    assert not luhn_valid("4111111111111112")
    assert verhoeff_valid(AADHAAR)
    assert verhoeff_valid("499118665246")
    assert not verhoeff_valid(AADHAAR_BAD)
    assert not luhn_valid("")
    assert not verhoeff_valid("12a4")


# --- true positives --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "card",
    [
        VISA,
        "4111 1111 1111 1111",
        "4111-1111-1111-1111",
        RUPAY,
        AMEX_GROUPED,
        "4222222222222",  # 13 digits
        "4111111111111111110",  # 19 digits
        "4111 1111 1111 1111 110",  # 19 digits, 4-4-4-4-3
    ],
)
def test_card_numbers_are_redacted(card: str) -> None:
    result = redact(f"My card {card} was charged twice.")
    assert result.text == "My card [CARD_NUMBER] was charged twice."
    assert [r.type for r in result.redactions] == [PIIType.CARD_NUMBER]


def test_card_last4_can_be_kept() -> None:
    result = redact("Card 4111-1111-1111-1111, please.", keep_card_last4=True)
    assert result.text == "Card [CARD_NUMBER ••1111], please."


def test_pan_is_redacted_in_either_case() -> None:
    assert redact("PAN: ABCPE1234F.").text == "PAN: [PAN]."
    assert redact("my pan is abcpe1234f").text == "my pan is [PAN]"


@pytest.mark.parametrize("aadhaar", [AADHAAR, "2345 6789 0124", "2345-6789-0124"])
def test_aadhaar_is_redacted(aadhaar: str) -> None:
    assert redact(f"Aadhaar {aadhaar} linked").text == "Aadhaar [AADHAAR] linked"


@pytest.mark.parametrize(
    "phone",
    [
        "9876543210",
        "+919876543210",
        "+91 98765 43210",
        "+91-98765-43210",
        "0091 9876543210",
        "09876543210",
        "98765 43210",
        "987-654-3210",
        "6123456789",
    ],
)
def test_indian_mobile_numbers_are_redacted(phone: str) -> None:
    assert redact(f"Call me on {phone} today").text == "Call me on [PHONE] today"


@pytest.mark.parametrize(
    "email", ["jane.doe@example.com", "a_b+cards@mail.example.co.in", "X9@college.ac.in"]
)
def test_emails_are_redacted(email: str) -> None:
    assert redact(f"Mail {email}, thanks").text == "Mail [EMAIL], thanks"


def test_mixed_text_returns_spans_but_not_values() -> None:
    text = (
        f"Card {VISA}, PAN ABCPE1234F, Aadhaar {AADHAAR}, "
        "phone +91 98765 43210, mail x.y@example.com."
    )
    result = redact(text)

    assert result.text == (
        "Card [CARD_NUMBER], PAN [PAN], Aadhaar [AADHAAR], phone [PHONE], mail [EMAIL]."
    )
    assert [r.type for r in result.redactions] == [
        PIIType.CARD_NUMBER,
        PIIType.PAN,
        PIIType.AADHAAR,
        PIIType.PHONE,
        PIIType.EMAIL,
    ]
    assert text[result.redactions[0].start : result.redactions[0].end] == VISA
    assert VISA not in repr(result.redactions)
    assert result.counts[PIIType.PHONE] == 1


def test_redaction_is_idempotent() -> None:
    once = redact(f"{VISA} and 9876543210", keep_card_last4=True).text
    assert redact(once, keep_card_last4=True).text == once


# --- false positives -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        # INR amounts in Indian and international grouping, with and without decimals.
        "Total due ₹1,23,456.78 by the 5th.",
        "Credit limit 1,00,00,000 rupees.",
        "Limit Rs. 10,00,000.00 and INR 2,50,000",
        "Spent 4,111,111,111,111,111 points",  # commas break the run
        # Phone-like amounts.
        "Paid ₹9876543210 last year",
        "Paid Rs 9876543210",
        "Paid INR9876543210",
        "Balance 9876543210.50",
        "Amount ₹ 98,76,54,321.00",
        # Dates and years.
        "Due 12/03/2025, statement 2025-03-12, year 2024",
        "Period 20250301-20250331",
        "From 01-04-2025 to 31-03-2026",
        # Project ids (transactions, lines, statements, payments, evidence ids).
        "txn t0085767, line l0000001, statement s000001, payment p000001",
        "cite sql:transactions:t0085767 and kg:Clause:rbi-cc-dc-directions-2025#23(5)",
        "chunk:hdfc-regalia-mitc-2025#0014",
        # Checksum failures.
        f"Aadhaar-like {AADHAAR_BAD}",
        "Card-like 4111111111111112",
        "Grouped card-like 4111 1111 1111 1112",
        # A Luhn-valid 16-digit run glued to letters or inside a longer number.
        f"TXN{VISA}",
        f"ref {VISA}99999",
        f"ARN 7{VISA}123456",
        # 16-digit Luhn-valid but starting with a non-network digit (e.g. a reference number).
        "Ref 1200340056007806",
        # Unix timestamps, short numbers, PIN codes, card last-4 masks.
        "at 1767225600 from 560032, card XXXX XXXX XXXX 1111",
        # Ten digits not starting 6-9, and eleven/nine digit numbers.
        "Account 5123456789, ref 98765432109, code 987654321",
        # Words that look a bit like PANs.
        "ABCDE12345, ABCDE1234, HDFC0001234 (IFSC), ABCQE1234F",
        # Not quite emails.
        "user@localhost, @handle, a@b",
    ],
)
def test_no_false_positives(text: str) -> None:
    result = redact(text)
    assert result.text == text, result.redactions
    assert result.redactions == ()


def test_amount_next_to_a_real_phone_number() -> None:
    text = "Refund of ₹1,23,456.78 confirmed; call 9876543210."
    assert redact(text).text == "Refund of ₹1,23,456.78 confirmed; call [PHONE]."


def test_twelve_digit_number_failing_verhoeff_is_not_a_phone_either() -> None:
    # 91 + a mobile number without a separator reads as a 12-digit number, not a phone.
    assert _types("ref 919876543210") == []
