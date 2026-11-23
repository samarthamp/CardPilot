"""Shared vocabulary of the knowledge graph: clause keys, topics, charge kinds, regulation groups.

Clause keys follow the evidence-id contract: ``<source_id>#<para>`` where ``para`` is the
paragraph as printed, with nested sub-items in brackets (``23``, ``23(5)``, ``91(6)(i)``). This
is the same format the statement-audit engine writes into ``audit_findings.clause_id``.

A clause can have several versions over time. The version in the fetched document has the plain
key. Any other version carries its first day in force: ``<source_id>#<para>@<YYYY-MM-DD>``. So
``rbi-cc-dc-directions-2025#23(5)`` is the paragraph in force until 31 March 2027 and
``rbi-cc-dc-directions-2025#23(5)@2027-04-01`` the text the 2026 amendment substitutes from
1 April 2027; ``rbi-cc-dc-master-direction-2022#8(a)@2022-07-01`` is the 2022 Master Direction
paragraph as it read before its March 2024 amendment.
"""

from __future__ import annotations

import re
from datetime import date

# The card-direction family: these get topic, correspondence and charge-governance links.
DIRECTIONS_2025 = "rbi-cc-dc-directions-2025"
AMENDMENT_2026 = "rbi-cc-dc-amendment-2026"
MASTER_DIRECTION_2022 = "rbi-cc-dc-master-direction-2022"
MD_2022_AMENDMENT_2024 = "rbi-cc-dc-md-2022-amendment-2024"
CARD_REGULATIONS: tuple[str, ...] = (
    DIRECTIONS_2025,
    AMENDMENT_2026,
    MASTER_DIRECTION_2022,
    MD_2022_AMENDMENT_2024,
)

# The 2025 Directions apply to commercial banks only (they supersede the 2022 Master Direction
# for them). SBI Card is an NBFC, so this scope is recorded on the SUPERSEDES edge and on the
# 2022 clauses' effective_to rather than silently applied to every issuer.
SUPERSESSION_SCOPE = "commercial banks"

_CLAUSE_KEY = re.compile(
    r"^(?P<source>[a-z0-9][a-z0-9-]*)#(?P<para>\d{1,3}(?:\([0-9a-z]{1,5}\))*)"
    r"(?:@(?P<version>\d{4}-\d{2}-\d{2}))?$"
)


def clause_key(source_id: str, para: str, version_from: date | None = None) -> str:
    key = f"{source_id}#{para}"
    if version_from is not None:
        key += f"@{version_from.isoformat()}"
    if not _CLAUSE_KEY.match(key):
        raise ValueError(f"malformed clause key {key!r}")
    return key


def parse_clause_key(key: str) -> tuple[str, str, date | None]:
    """(source_id, para, version start or None) of a clause key."""
    match = _CLAUSE_KEY.match(key)
    if not match:
        raise ValueError(f"malformed clause key {key!r}")
    version = match.group("version")
    return (
        match.group("source"),
        match.group("para"),
        date.fromisoformat(version) if version else None,
    )


def para_parent(para: str) -> str | None:
    """``23(5)(a)`` -> ``23(5)``, ``23(5)`` -> ``23``, ``23`` -> None."""
    cut = para.rfind("(")
    return para[:cut] if cut > 0 else None


# Fixed topic vocabulary for (Clause)-[:ABOUT]->(Topic). One line each, shown to the extractor.
TOPICS: dict[str, str] = {
    "applicability": "scope, commencement, definitions, which entities the directions cover",
    "eligibility_to_issue": "which entities may issue credit cards; net worth, approvals, tie-ups",
    "governance_policy": "board-approved policy, internal controls, compliance oversight",
    "application_kfs": "card application, key fact statement, reasons for rejection, onboarding",
    "mitc_disclosure": "Most Important Terms and Conditions: contents and when they are disclosed",
    "unsolicited_cards": "unsolicited cards, upgrades or credit facilities; explicit consent",
    "card_activation": "activation of issued cards, OTP consent, closing cards never activated",
    "credit_limit": "setting, raising or changing the credit limit; over-limit; consent",
    "underwriting": "credit assessment, independent risk evaluation before issuing a card",
    "card_types": "add-on, business, corporate, charge cards; cards linked to overdraft accounts",
    "form_factor": "form factors other than plastic cards (wearables etc.) and their controls",
    "closure": "closure of card accounts on request or for inactivity; timelines, penalties",
    "interest": "interest rates, APR, interest calculation, interest-free period",
    "late_fee": "late payment charges, past-due status and how it is computed",
    "minimum_due": "minimum amount due, negative amortisation, implications of paying only MAD",
    "fees_and_charges": "annual, joining and other charges; changes in charges; hidden charges",
    "billing_statement": "bills and statements: dispatch, payment window, billing cycle, errors",
    "payments_and_refunds": "payment modes, debits to the card account, adjusting refunds",
    "reporting_to_cic": "reporting to credit information companies, default reporting",
    "debt_collection": "recovery of dues, recovery agents, fair practices",
    "mis_selling_and_conduct": "mis-selling, conduct of DSAs/DMAs and staff, customer protection",
    "co_branding": "co-branded cards, the co-branding partner's role, due diligence",
    "grievance_redressal": "grievance mechanism, compensation, timelines, ombudsman",
    "data_confidentiality": "customer information confidentiality, consent for sharing data",
    "outsourcing": "outsourcing of services and its risk management",
    "kyc_aml": "KYC, AML and CFT obligations",
    "fraud_and_security": "loss, theft or unauthorised use; blocking cards; security controls",
    "insurance_cover": "insurance cover offered with cards, nominations, claims",
    "rewards_and_benefits": "reward points, cashback, benefits, their disclosure or withdrawal",
    "debit_cards": "provisions specific to debit cards",
    "repeal_and_exemptions": "repeal of earlier circulars, exemptions, interpretation",
}

# Charge kinds for (Fee|Term)-[:GOVERNED_BY]->(Clause). The keys match Fee.kind / Term.kind in
# the product subgraph wherever the catalog has such a fact; the others (over_limit_fee,
# gst_on_fees, closure_charge, penal_charges) exist only in the regulation links.
CHARGE_KINDS: dict[str, str] = {
    "joining_fee": "one-time joining fee",
    "annual_fee": "annual or renewal membership fee, including its waiver",
    "add_on_card_fee": "fee for an add-on (supplementary) card",
    "finance_charge": "interest / finance charges on revolving balances (APR)",
    "late_payment_fee": "late payment charges when the account is past due",
    "cash_advance_fee": "fee on cash withdrawals (cash advance)",
    "forex_markup": "markup or fee on foreign-currency transactions",
    "reward_redemption_fee": "fee charged for redeeming reward points",
    "over_limit_fee": "charges for exceeding the credit limit",
    "gst_on_fees": "taxes (GST) levied on fees and interest; not capitalised",
    "closure_charge": "charges on closing a card account",
    "penal_charges": "penal or other charges and how changes to charges are made",
    "minimum_amount_due": "how the minimum amount due is set",
    "interest_free_period": "the interest-free (grace) period",
}

# Catalog field -> Fee kind (product subgraph). Fields not listed here map elsewhere: see
# cardpilot.kg.product.FIELD_MAPPING for the full table.
FEE_FIELD_KIND: dict[str, str] = {
    "joining_fee_inr": "joining_fee",
    "annual_fee_inr": "annual_fee",
    "annual_fee_waiver": "annual_fee",
    "finance_charge_monthly_pct": "finance_charge",
    "late_payment_fee_slabs": "late_payment_fee",
    "cash_advance_fee": "cash_advance_fee",
    "forex_markup_pct": "forex_markup",
    "add_on_card_fee_inr": "add_on_card_fee",
    "reward_redemption_fee_inr": "reward_redemption_fee",
}
TERM_FIELD_KIND: dict[str, str] = {
    "min_amount_due": "minimum_amount_due",
    "interest_free_period_days": "interest_free_period",
    "reward_point_value_inr": "reward_point_value",
}
BENEFIT_FIELDS: frozenset[str] = frozenset(
    {
        "domestic_lounge_access",
        "international_lounge_access",
        "fuel_surcharge_waiver",
        "welcome_benefit",
        "milestone_benefit",
    }
)

ISSUER_NAMES: dict[str, str] = {
    "hdfc": "HDFC Bank",
    "icici": "ICICI Bank",
    "axis": "Axis Bank",
    "sbi-card": "SBI Card",
}

# Issuer.entity_type: "bank" (a commercial bank) or "nbfc". It matters for regulation questions:
# the corpus's 2025 Directions apply to commercial banks only (their para 3; see
# SUPERSESSION_SCOPE), and SBI Cards and Payment Services Ltd is an RBI-registered NBFC, not a
# bank, so for SBI Card the 2022 Master Direction's end date and the 2025 text do not apply
# as they do for HDFC, ICICI and Axis. Data only: templates do not branch on it yet (the NBFC
# scope decision is pending).
ISSUER_ENTITY_TYPES: dict[str, str] = {
    "hdfc": "bank",
    "icici": "bank",
    "axis": "bank",
    "sbi-card": "nbfc",
}
