"""Orchestrate the generator and write the warehouse, Parquet copies, labels and manifest."""

from __future__ import annotations

import calendar
import hashlib
import json
import logging
import os
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from cardpilot.catalog.build import load_catalog
from cardpilot.catalog.schema import TARGET_CARDS, load_target_cards
from cardpilot.config import REPO_ROOT, SynthSettings
from cardpilot.synth.anomalies import select_injections
from cardpilot.synth.merchants import Merchant, build_merchants
from cardpilot.synth.rules import Assumption, CardRules, add_months, build_card_rules
from cardpilot.synth.statements import CODE_LINE, Biller, Ledger, TxnArrays
from cardpilot.synth.transactions import generate_transactions
from cardpilot.synth.users import generate_population

log = logging.getLogger(__name__)

GENERATOR_VERSION = "cardpilot.synth 1"
_EPOCH_ORDINAL = date(1970, 1, 1).toordinal()

# Warehouse schema (the shared contract, documented in data/README.md).
WAREHOUSE_DDL: dict[str, str] = {
    "users": """
        user_id VARCHAR PRIMARY KEY, name VARCHAR NOT NULL, city VARCHAR NOT NULL,
        city_tier INTEGER NOT NULL, age INTEGER NOT NULL, persona VARCHAR NOT NULL,
        monthly_income_inr DECIMAL(12,2) NOT NULL, joined_on DATE NOT NULL""",
    "cards": """
        card_id VARCHAR PRIMARY KEY, name VARCHAR NOT NULL, issuer VARCHAR NOT NULL,
        segment VARCHAR NOT NULL""",
    "user_cards": """
        user_card_id VARCHAR PRIMARY KEY, user_id VARCHAR NOT NULL, card_id VARCHAR NOT NULL,
        last4 VARCHAR NOT NULL, opened_on DATE NOT NULL, credit_limit_inr DECIMAL(12,2) NOT NULL,
        billing_day INTEGER NOT NULL, payment_due_days INTEGER NOT NULL,
        payment_habit VARCHAR NOT NULL""",
    "merchants": """
        merchant_id VARCHAR PRIMARY KEY, name VARCHAR NOT NULL, category VARCHAR NOT NULL,
        mcc VARCHAR NOT NULL, is_online BOOLEAN NOT NULL, city VARCHAR""",
    "transactions": """
        txn_id VARCHAR PRIMARY KEY, user_card_id VARCHAR NOT NULL, merchant_id VARCHAR NOT NULL,
        txn_at TIMESTAMP NOT NULL, descriptor VARCHAR NOT NULL, amount_inr DECIMAL(12,2) NOT NULL,
        original_currency VARCHAR NOT NULL, original_amount DECIMAL(12,2) NOT NULL,
        is_international BOOLEAN NOT NULL, channel VARCHAR NOT NULL,
        statement_id VARCHAR NOT NULL""",
    "statements": """
        statement_id VARCHAR PRIMARY KEY, user_card_id VARCHAR NOT NULL,
        period_start DATE NOT NULL, period_end DATE NOT NULL, statement_date DATE NOT NULL,
        due_date DATE NOT NULL, opening_balance_inr DECIMAL(12,2) NOT NULL,
        purchases_inr DECIMAL(12,2) NOT NULL, payments_inr DECIMAL(12,2) NOT NULL,
        credits_inr DECIMAL(12,2) NOT NULL, fees_inr DECIMAL(12,2) NOT NULL,
        interest_inr DECIMAL(12,2) NOT NULL, gst_inr DECIMAL(12,2) NOT NULL,
        total_due_inr DECIMAL(12,2) NOT NULL, minimum_due_inr DECIMAL(12,2) NOT NULL,
        reward_points INTEGER NOT NULL""",
    "statement_lines": """
        line_id VARCHAR PRIMARY KEY, statement_id VARCHAR NOT NULL, line_type VARCHAR NOT NULL,
        txn_id VARCHAR, posted_on DATE NOT NULL, description VARCHAR NOT NULL,
        amount_inr DECIMAL(12,2) NOT NULL, related_line_id VARCHAR""",
    "payments": """
        payment_id VARCHAR PRIMARY KEY, user_card_id VARCHAR NOT NULL,
        statement_id VARCHAR NOT NULL, paid_on DATE NOT NULL, amount_inr DECIMAL(12,2) NOT NULL,
        method VARCHAR NOT NULL""",
}
LABELS_DDL: dict[str, str] = {
    "injected_anomalies": """
        anomaly_id VARCHAR PRIMARY KEY, statement_id VARCHAR NOT NULL, line_id VARCHAR NOT NULL,
        anomaly_type VARCHAR NOT NULL, charged_inr DECIMAL(12,2) NOT NULL,
        expected_inr DECIMAL(12,2) NOT NULL, note VARCHAR NOT NULL""",
    "generator_assumptions": """
        assumption_id VARCHAR PRIMARY KEY, card_id VARCHAR NOT NULL, field VARCHAR NOT NULL,
        kind VARCHAR NOT NULL, value VARCHAR NOT NULL, detail VARCHAR NOT NULL""",
}
PRIMARY_KEYS = {
    "users": "user_id",
    "cards": "card_id",
    "user_cards": "user_card_id",
    "merchants": "merchant_id",
    "transactions": "txn_id",
    "statements": "statement_id",
    "statement_lines": "line_id",
    "payments": "payment_id",
    "injected_anomalies": "anomaly_id",
    "generator_assumptions": "assumption_id",
}

# Generator-wide modelling choices, recorded with card_id "*" (also in data/README.md).
SIMPLIFICATIONS: tuple[tuple[str, str], ...] = (
    (
        "interest",
        "Finance charge = sum over the cycle's days of the end-of-day interest-bearing "
        "principal / days in cycle × monthly rate (average daily balance), rounded half up to the "
        "paisa. Principal: purchases add; payments, refunds and cashback subtract (floored at 0); "
        "on each day debits apply before credits. Fees, interest, GST, markups and surcharges are "
        "never principal. Charged only when the previous statement's total due was not paid in "
        "full by its due date.",
    ),
    (
        "payments",
        "Payments reduce principal first; any excess sits against charges. Each "
        "statement gets at most one payment, made during the next cycle; payments after the "
        "window's last statement are not in the warehouse. Each card has a usual method drawn "
        "by habit (upi, netbanking, autopay, neft_imps; 10% of manual payments use another "
        "manual channel); autopay cards pay the total (habit full) or the minimum (habit "
        "minimum) on the due date.",
    ),
    (
        "credit_limit",
        "A purchase is declined (never posted) when, with its own markup, GST and fuel "
        "surcharge, it would take the outstanding balance (opening balance + everything "
        "authorised in the cycle − payments received so far) above the credit limit; a refund "
        "posts only if its purchase did. Statement-date fees, interest and GST can still push "
        "the total due slightly over the limit.",
    ),
    (
        "spend",
        "Each user has a card-spend target = monthly income × a persona share (median 21% "
        "student, 29% salaried and family, 34% traveller and small business; log-normal spread "
        "σ 0.3); rent paid by card comes on top. Ticket sizes are scaled so the expected spend "
        "over the window meets the target; realised spend varies with the draws and declines.",
    ),
    (
        "minimum_due",
        "MAD = min(total due, max(floor, this statement's fees + interest + GST + "
        "pct × (total due − those charges), the pct part rounded up to the rupee)). Unpaid MAD "
        "from earlier statements, EMI and over-limit amounts are not added (none are modelled).",
    ),
    (
        "late_fee",
        "Charged on the next statement (posted on its statement date) when payments "
        "for the previous statement by due date + 3 days are below its MAD. The slab is looked "
        "up on previous total due − payments by the due date; a slab covers amounts up to and "
        "including its max_due_inr. The 'extra ₹100 after two missed MADs' rules are not "
        "modelled.",
    ),
    (
        "gst",
        "18% of each joining, annual, late, finance-charge, forex-markup and cash-advance "
        "fee line, rounded half up to the paisa, as its own line pointing at the fee. The fuel "
        "surcharge is treated as a pass-through levy without GST.",
    ),
    (
        "annual_fee",
        "Joining fee on the first statement of cards opened inside the window. "
        "Annual fee on the statement whose period contains a card anniversary, unless spend "
        "in the year before the anniversary reaches the waiver spend. Spend is net of refunds: "
        "purchases minus refunds posted in that year, both only at merchants whose category "
        "the waiver's conditions do not exclude. The warehouse starts at the window, so spend "
        "before the window start does not count; cards opened earlier start with a zero "
        "balance.",
    ),
    (
        "forex_markup",
        "One markup line per international purchase (posted with it) at the "
        "card's forex_markup_pct of the INR amount. International purchases are never refunded; "
        "no dynamic currency conversion.",
    ),
    (
        "fuel_surcharge",
        "1% of every fuel purchase (rounded half up), waived per the card's "
        "fuel_surcharge_waiver: transaction size within [min, max] inclusive, waiver = min(the "
        "surcharge, pct × amount, cap left in the statement cycle), in transaction order.",
    ),
    (
        "rewards",
        "Per purchase: a rule naming the merchant's brand wins (even over an "
        "exclusion); else nothing if the category is excluded; else the category's rule; else "
        "all_other. Cashback = floor(amount × rate%) in paise; points = floor(amount / per_inr) × "
        "rate. Each rule has its own cap, except rules with the same cap_group, which share "
        "one cap (one running total per cap period); caps are consumed in transaction order. "
        "Minimum-transaction conditions and reversals on refunds are not modelled. "
        "statements.reward_points = points or miles earned on that statement's purchases; "
        "cashback earned on a statement is credited as one cashback line on the next "
        "statement, posted on its statement date.",
    ),
    (
        "not_modelled",
        "Cash advances, EMI conversions, over-limit fees, add-on cards, "
        "reward redemptions and disputes are not generated.",
    ),
)


@dataclass(frozen=True)
class SynthResult:
    out_dir: Path
    row_counts: dict[str, int]
    table_hashes: dict[str, str]
    anomaly_counts: dict[str, int]
    n_statements: int
    n_assumptions: int


def window_end(settings: SynthSettings) -> date:
    """The last day of the window: ``months`` after ``start``, minus one day."""
    first = add_months(settings.start.replace(day=1), settings.months)
    last_day = calendar.monthrange(first.year, first.month)[1]
    return first.replace(day=min(settings.start.day, last_day)) - timedelta(days=1)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ids(prefix: str, n: int, width: int) -> np.ndarray:
    width = max(width, len(str(n)))
    return np.array([f"{prefix}{i + 1:0{width}d}" for i in range(n)], dtype=object)


def _lookup(ids: np.ndarray, index: np.ndarray) -> np.ndarray:
    """ids[index] as an object array, None where index is -1."""
    out = np.full(len(index), None, dtype=object)
    present = index >= 0
    out[present] = ids[index[present]]
    return out


def _dates(ordinals: Iterable[int]) -> np.ndarray:
    return (np.fromiter(ordinals, dtype=np.int64) - _EPOCH_ORDINAL).astype("datetime64[D]")


def build_warehouse(
    settings: SynthSettings,
    out_dir: Path,
    *,
    catalog_path: Path | None = None,
    targets_path: Path = TARGET_CARDS,
    readme_path: Path | None = None,
) -> SynthResult:
    """Generate everything for ``settings`` and write it under ``out_dir``."""
    catalog_file = catalog_path or (REPO_ROOT / "data" / "catalog" / "cards.yaml")
    catalog = load_catalog(catalog_file)
    targets = load_target_cards(targets_path)
    card_rules, assumptions = build_card_rules(catalog, targets)
    if not card_rules:
        raise ValueError("no target card is in the catalog")
    start, end = settings.start, window_end(settings)
    log.info("window %s to %s, %d cards with rules", start, end, len(card_rules))

    rng = np.random.default_rng(settings.seed)
    merchants = build_merchants()
    population = generate_population(rng, settings.n_users, start, card_rules)
    txns = generate_transactions(rng, population, merchants, card_rules, start, end)
    arrays = TxnArrays.from_frame(txns, len(population.user_cards))
    biller = Biller(arrays, merchants, population.user_cards, card_rules, start, end, settings.seed)

    eligibility = biller.run_pass({}, None)
    anomaly_rng = np.random.default_rng([settings.seed, 3])
    injections, counts = select_injections(eligibility, settings.anomaly_rate, anomaly_rng)
    ledger = Ledger(n_base_txns=len(txns))
    biller.run_pass(injections, ledger)
    log.info(
        "%d statements, %d lines, %d anomalies",
        len(ledger.s_uc),
        len(ledger.l_stmt),
        len(ledger.labels),
    )

    tables, labels = _assemble(
        population.users, population.user_cards, merchants, card_rules, txns, ledger, assumptions
    )
    hashes = _write(out_dir, tables, labels)
    manifest = {
        "generator": GENERATOR_VERSION,
        "seed": settings.seed,
        "config": settings.model_dump(mode="json"),
        "window": {"start": start.isoformat(), "end": end.isoformat()},
        "catalog": {"file": _rel(catalog_file), "sha256": _sha256_file(catalog_file)},
        "target_cards": {"file": _rel(targets_path), "sha256": _sha256_file(targets_path)},
        "tables": {name: {"rows": len(df), "sha256": hashes[name]} for name, df in tables.items()},
        "labels": {name: {"rows": len(df), "sha256": hashes[name]} for name, df in labels.items()},
        "declined_purchases": biller.declined,
        "anomalies": {
            "statements": len(ledger.s_uc),
            "anomalous_statements": len(ledger.labels),
            "rate": round(len(ledger.labels) / max(1, len(ledger.s_uc)), 5),
            "by_type": counts,
        },
    }
    (out_dir / "warehouse.manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if readme_path is not None:
        update_readme(readme_path, labels["generator_assumptions"])
    return SynthResult(
        out_dir=out_dir,
        row_counts={name: len(df) for name, df in {**tables, **labels}.items()},
        table_hashes=hashes,
        anomaly_counts=counts,
        n_statements=len(ledger.s_uc),
        n_assumptions=len(labels["generator_assumptions"]),
    )


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return path.name


# ---------------------------------------------------------------------------------------------
_TYPE_LABEL = {
    "joining_fee": "JOINING FEE",
    "annual_fee": "ANNUAL MEMBERSHIP FEE",
    "late_fee": "LATE PAYMENT CHARGES",
    "finance_charge": "FINANCE CHARGES",
    "forex_markup": "FOREIGN CURRENCY MARKUP",
    "fuel_surcharge": "FUEL SURCHARGE",
    "fuel_surcharge_waiver": "FUEL SURCHARGE WAIVER",
    "cash_advance_fee": "CASH ADVANCE FEE",
    "cashback": "CASHBACK CREDIT",
}


def _assemble(
    users: pd.DataFrame,
    user_cards: pd.DataFrame,
    merchants: list[Merchant],
    card_rules: dict[str, CardRules],
    txns: pd.DataFrame,
    ledger: Ledger,
    assumptions: list[Assumption],
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    uc_ids = user_cards["user_card_id"].to_numpy()
    merchant_ids = _ids("m", len(merchants), 4)

    # statements
    s_values = np.array(ledger.s_values, dtype=np.int64).reshape(-1, 14)
    statement_ids = _ids("s", len(ledger.s_uc), 6)
    statements = pd.DataFrame(
        {
            "statement_id": statement_ids,
            "user_card_id": uc_ids[np.array(ledger.s_uc, dtype=np.int64)],
            "period_start": _dates(s_values[:, 1]),
            "period_end": _dates(s_values[:, 2]),
            "statement_date": _dates(s_values[:, 2]),
            "due_date": _dates(s_values[:, 3]),
            "opening_balance_inr": s_values[:, 4],
            "purchases_inr": s_values[:, 5],
            "payments_inr": s_values[:, 6],
            "credits_inr": s_values[:, 7],
            "fees_inr": s_values[:, 8],
            "interest_inr": s_values[:, 9],
            "gst_inr": s_values[:, 10],
            "total_due_inr": s_values[:, 11],
            "minimum_due_inr": s_values[:, 12],
            "reward_points": s_values[:, 13],
        }
    )

    # transactions: billed base transactions plus injected duplicates, numbered by time
    n_base = len(txns)
    billed = np.flatnonzero(ledger.txn_stmt >= 0)
    extra_src = np.array(ledger.extra_src, dtype=np.int64)
    rows = np.concatenate([billed, extra_src])
    internal = np.concatenate([billed, n_base + np.arange(len(extra_src))])
    ts = txns["ts"].to_numpy().astype("datetime64[s]").astype(np.int64)
    all_ts = np.concatenate([ts[billed], np.array(ledger.extra_ts, dtype=np.int64)])
    all_stmt = np.concatenate(
        [ledger.txn_stmt[billed], np.array(ledger.extra_stmt, dtype=np.int64)]
    )
    uc_of = txns["uc_idx"].to_numpy()[rows]
    order = np.lexsort((uc_of, all_ts))
    txn_ids = _ids("t", len(order), 7)
    internal_to_id = np.full(n_base + len(extra_src), None, dtype=object)
    internal_to_id[internal[order]] = txn_ids
    src = txns.iloc[rows[order]]
    is_intl = src["is_international"].to_numpy()
    transactions = pd.DataFrame(
        {
            "txn_id": txn_ids,
            "user_card_id": uc_ids[uc_of[order]],
            "merchant_id": merchant_ids[src["merchant_idx"].to_numpy()],
            "txn_at": all_ts[order].astype("datetime64[s]"),
            "descriptor": src["descriptor"].to_numpy(),
            "amount_inr": src["amount_paise"].to_numpy(),
            "original_currency": src["original_currency"].to_numpy(),
            "original_amount": src["original_minor"].to_numpy(),
            "is_international": is_intl,
            "channel": src["channel"].to_numpy(),
            "statement_id": statement_ids[all_stmt[order]],
        }
    )
    descriptor_of = dict(zip(internal[order].tolist(), src["descriptor"].tolist(), strict=True))

    # payments, numbered by card then date (their creation order)
    payment_ids = _ids("p", len(ledger.p_uc), 6)
    methods = np.array(ledger.p_method, dtype=object)
    payments = pd.DataFrame(
        {
            "payment_id": payment_ids,
            "user_card_id": uc_ids[np.array(ledger.p_uc, dtype=np.int64)],
            "statement_id": statement_ids[np.array(ledger.p_stmt, dtype=np.int64)],
            "paid_on": _dates(ledger.p_day),
            "amount_inr": np.array(ledger.p_amount, dtype=np.int64),
            "method": methods,
        }
    )

    # statement lines
    n_lines = len(ledger.l_stmt)
    line_ids = _ids("l", n_lines, 7)
    code = np.frombuffer(ledger.l_code, dtype=np.int64)
    txn_internal = np.frombuffer(ledger.l_txn, dtype=np.int64)
    related = np.frombuffer(ledger.l_related, dtype=np.int64)
    aux = np.frombuffer(ledger.l_aux, dtype=np.int64)
    types = np.array([CODE_LINE[int(c)] for c in range(max(CODE_LINE) + 1)], dtype=object)[code]
    descriptions: list[str] = []
    for i in range(n_lines):
        kind = types[i]
        if kind in ("purchase", "refund"):
            text = descriptor_of[int(txn_internal[i])]
            descriptions.append(text if kind == "purchase" else f"REFUND {text}")
        elif kind == "payment":
            method = str(methods[int(aux[i])]).upper().replace("_", " ")
            descriptions.append(f"PAYMENT RECEIVED {method} - THANK YOU")
        elif kind == "gst":
            descriptions.append(f"IGST ON {_TYPE_LABEL[types[int(related[i])]]}")
        else:
            descriptions.append(_TYPE_LABEL[kind])
    lines = pd.DataFrame(
        {
            "line_id": line_ids,
            "statement_id": statement_ids[np.frombuffer(ledger.l_stmt, dtype=np.int64)],
            "line_type": types,
            "txn_id": _lookup(internal_to_id, txn_internal),
            "posted_on": _dates(np.frombuffer(ledger.l_posted, dtype=np.int64)),
            "description": np.array(descriptions, dtype=object),
            "amount_inr": np.frombuffer(ledger.l_amount, dtype=np.int64),
            "related_line_id": _lookup(line_ids, related),
        }
    )

    tables = {
        "users": pd.DataFrame(
            {
                "user_id": users["user_id"],
                "name": users["name"],
                "city": users["city"],
                "city_tier": users["city_tier"],
                "age": users["age"],
                "persona": users["persona"],
                "monthly_income_inr": users["monthly_income_paise"],
                "joined_on": _dates(d.toordinal() for d in users["joined_on"]),
            }
        ),
        "cards": pd.DataFrame(
            [
                {"card_id": r.card_id, "name": r.name, "issuer": r.issuer, "segment": r.segment}
                for r in card_rules.values()
            ]
        ),
        "user_cards": pd.DataFrame(
            {
                "user_card_id": user_cards["user_card_id"],
                "user_id": user_cards["user_id"],
                "card_id": user_cards["card_id"],
                "last4": user_cards["last4"],
                "opened_on": _dates(d.toordinal() for d in user_cards["opened_on"]),
                "credit_limit_inr": user_cards["credit_limit_paise"],
                "billing_day": user_cards["billing_day"],
                "payment_due_days": user_cards["payment_due_days"],
                "payment_habit": user_cards["payment_habit"],
            }
        ),
        "merchants": pd.DataFrame(
            {
                "merchant_id": merchant_ids,
                "name": [m.name for m in merchants],
                "category": [m.category for m in merchants],
                "mcc": [m.mcc for m in merchants],
                "is_online": [m.is_online for m in merchants],
                "city": [m.city for m in merchants],
            }
        ),
        "transactions": transactions,
        "statements": statements,
        "statement_lines": lines,
        "payments": payments,
    }

    labels = {
        "injected_anomalies": pd.DataFrame(
            {
                "anomaly_id": _ids("a", len(ledger.labels), 4),
                "statement_id": [statement_ids[s] for s, *_ in ledger.labels],
                "line_id": [line_ids[li] for _, li, *_ in ledger.labels],
                "anomaly_type": [kind for _, _, kind, *_ in ledger.labels],
                "charged_inr": np.array([c for *_, c, _, _ in ledger.labels], dtype=np.int64),
                "expected_inr": np.array([e for *_, e, _ in ledger.labels], dtype=np.int64),
                "note": [note for *_, note in ledger.labels],
            }
        ),
        "generator_assumptions": _assumptions_frame(assumptions),
    }
    return tables, labels


def _assumptions_frame(assumptions: list[Assumption]) -> pd.DataFrame:
    rows = [
        Assumption("*", topic, "simplification", "", text) for topic, text in SIMPLIFICATIONS
    ] + assumptions
    return pd.DataFrame(
        {
            "assumption_id": _ids("g", len(rows), 3),
            "card_id": [a.card_id for a in rows],
            "field": [a.field for a in rows],
            "kind": [a.kind for a in rows],
            "value": [a.value for a in rows],
            "detail": [a.detail for a in rows],
        }
    )


# ---------------------------------------------------------------------------------------------
_MONEY = {
    "users": ("monthly_income_inr",),
    "user_cards": ("credit_limit_inr",),
    "transactions": ("amount_inr", "original_amount"),
    "statements": (
        "opening_balance_inr",
        "purchases_inr",
        "payments_inr",
        "credits_inr",
        "fees_inr",
        "interest_inr",
        "gst_inr",
        "total_due_inr",
        "minimum_due_inr",
    ),
    "statement_lines": ("amount_inr",),
    "payments": ("amount_inr",),
    "injected_anomalies": ("charged_inr", "expected_inr"),
}


def _insert(con: duckdb.DuckDBPyConnection, name: str, ddl: str, frame: pd.DataFrame) -> None:
    con.execute(f"CREATE TABLE {name} ({ddl})")
    money = set(_MONEY.get(name, ()))
    select = ", ".join(
        f"CAST(CAST({c} AS DECIMAL(18,2)) * 0.01 AS DECIMAL(12,2)) AS {c}" if c in money else c
        for c in frame.columns
    )
    con.register("frame_view", frame)
    con.execute(f"INSERT INTO {name} SELECT {select} FROM frame_view")
    con.unregister("frame_view")


def table_hash(con: duckdb.DuckDBPyConnection, name: str) -> str:
    """sha256 over the table's rows in primary-key order (values as text, unit-separated)."""
    digest = hashlib.sha256()
    columns = [r[0] for r in con.execute(f"DESCRIBE {name}").fetchall()]
    digest.update(("\x1f".join(columns) + "\n").encode())
    cursor = con.execute(f"SELECT * FROM {name} ORDER BY {PRIMARY_KEYS[name]}")
    while batch := cursor.fetchmany(20000):
        for row in batch:
            digest.update(("\x1f".join(str(v) for v in row) + "\n").encode())
    return digest.hexdigest()


def _write_db(path: Path, ddl: dict[str, str], frames: dict[str, pd.DataFrame]) -> dict[str, str]:
    tmp = path.with_suffix(".duckdb.tmp")
    tmp.unlink(missing_ok=True)
    hashes: dict[str, str] = {}
    con = duckdb.connect(str(tmp))
    try:
        for name, frame in frames.items():
            _insert(con, name, ddl[name], frame)
            hashes[name] = table_hash(con, name)
        con.execute("CHECKPOINT")
    finally:
        con.close()
    os.replace(tmp, path)
    return hashes


def _write(
    out_dir: Path, tables: dict[str, pd.DataFrame], labels: dict[str, pd.DataFrame]
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = _write_db(out_dir / "warehouse.duckdb", WAREHOUSE_DDL, tables)
    hashes |= _write_db(out_dir / "labels.duckdb", LABELS_DDL, labels)
    parquet_tmp = out_dir / "parquet.tmp"
    shutil.rmtree(parquet_tmp, ignore_errors=True)
    parquet_tmp.mkdir()
    con = duckdb.connect(str(out_dir / "warehouse.duckdb"), read_only=True)
    try:
        for name in tables:
            target = parquet_tmp / f"{name}.parquet"
            con.execute(
                f"COPY (SELECT * FROM {name} ORDER BY {PRIMARY_KEYS[name]}) "
                f"TO '{target}' (FORMAT parquet)"
            )
    finally:
        con.close()
    shutil.rmtree(out_dir / "parquet", ignore_errors=True)
    os.replace(parquet_tmp, out_dir / "parquet")
    return hashes


# ---------------------------------------------------------------------------------------------
README_BEGIN = "<!-- BEGIN generator_assumptions (written by `cardpilot data synth`) -->"
README_END = "<!-- END generator_assumptions -->"


def update_readme(path: Path, assumptions: pd.DataFrame) -> None:
    """Rewrite the generated assumptions table between the markers in data/README.md."""
    rows = ["| id | card | field | kind | value | detail |", "|---|---|---|---|---|---|"]
    for r in assumptions.itertuples(index=False):
        cells = [str(v).replace("|", "\\|").replace("\n", " ") for v in r]
        rows.append("| " + " | ".join(cells) + " |")
    block = "\n".join([README_BEGIN, "", *rows, "", README_END])
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if README_BEGIN in text and README_END in text:
        head, rest = text.split(README_BEGIN, 1)
        tail = rest.split(README_END, 1)[1]
        text = head + block + tail
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    path.write_text(text, encoding="utf-8")
