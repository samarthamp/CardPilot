"""Shared machinery of the templated, computed-gold builders: T2 relational, T3 aggregation and
T5 compositional.

* :class:`Kit` loads what the gold is computed from: the verified catalog
  (``data/catalog/cards.yaml``, with the graph's fact ids), the warehouse merchants, the
  warehouse itself (read-only), the eval-only ``labels.duckdb`` (T5 verdicts only), the chunk
  corpus and the regulation clauses. It also knows which evidence ids exist, so the post-checks
  can resolve every ``kg:`` and ``sql:`` id an item cites.
* :class:`Family` / :class:`Template`: every question comes from a template, and templates come
  in families of at least two variants. ``Family.v1`` names the variants golden set v1 uses; the
  rest are reserved for the router-train split, which needs templates disjoint from v1.
* :func:`paraphrase`: one ``paraphraser`` call per batch; a rewrite that drops a ``keep`` string
  (card names, amounts, months, merchants, GST wording, the what-if clause) falls back to the
  template text and is flagged ``paraphrase_fallback``.
* :func:`critic_review`: the shared critic, here a paraphrase-faithfulness and realism check
  (the arithmetic is the code's job, not the critic's).

Gold values are never produced by an LLM: every value comes from code in ``t2.py``, ``t3.py`` and
``t5.py`` over the catalog and the warehouse, and ``meta.computation`` records how.
"""

from __future__ import annotations

import json
import logging
import random
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from functools import cached_property
from pathlib import Path
from typing import Any, Final

import duckdb
import yaml

from cardpilot.agent.state import parse_evidence_id
from cardpilot.evaluation.golden.corpus import Corpus, squash
from cardpilot.evaluation.golden.draft import Candidate, DraftResult, finalize
from cardpilot.evaluation.golden.llm import (
    PARAPHRASE_SCHEMA,
    CallStats,
    chunked,
    critique,
    prompt,
    prompt_ids,
    render_for_critic,
    run_batches,
    structured,
)
from cardpilot.evaluation.schema import QuestionType
from cardpilot.llm.client import LLMClient, QuotaPausedError

log = logging.getLogger(__name__)

PARAPHRASE_BATCH: Final = 15
CRITIC_BATCH: Final = 12

# Complete months of the warehouse (warehouse conventions): Oct 2025 - Aug 2026.
MONTHS: Final[tuple[date, ...]] = tuple(
    date(2025 + (9 + i) // 12, (9 + i) % 12 + 1, 1) for i in range(11)
)
WINDOW_END: Final = date(2026, 9, 1)  # exclusive end of the complete months

MONTH_NAMES: Final = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)

# Short card names for question text (the catalog names are the issuers' full product names).
SHORT_NAMES: Final[dict[str, str]] = {
    "icici-amazon-pay": "Amazon Pay ICICI card",
    "icici-coral": "ICICI Coral card",
    "icici-sapphiro": "ICICI Sapphiro card",
    "icici-hpcl-super-saver": "ICICI HPCL Super Saver card",
    "hdfc-millennia": "HDFC Millennia card",
    "hdfc-regalia-gold": "HDFC Regalia Gold card",
    "hdfc-swiggy": "Swiggy HDFC card",
    "hdfc-indianoil": "IndianOil HDFC card",
    "axis-ace": "Axis ACE card",
    "axis-flipkart": "Flipkart Axis card",
    "axis-atlas": "Axis Atlas card",
    "axis-myzone": "Axis MY Zone card",
    "sbi-simplyclick": "SimplyCLICK SBI Card",
    "sbi-cashback": "Cashback SBI Card",
    "sbi-bpcl": "BPCL SBI Card",
}

# Bank-issued cards: RBI-rule questions are in scope only for these (SBI Card is an NBFC,
# decision 2026-11-29).
NBFC_ISSUERS: Final = frozenset({"sbi-card"})

ISSUER_LABELS: Final[dict[str, str]] = {
    "hdfc": "HDFC Bank",
    "icici": "ICICI Bank",
    "axis": "Axis Bank",
    "sbi-card": "SBI Card",
}


# ---------------------------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------------------------


def inr(amount: float | Decimal | int, *, paise: bool | None = None) -> str:
    """``₹1,23,456.78`` (Indian digit grouping). Whole rupees print without paise unless asked."""
    value = round(float(amount), 2)
    negative = value < 0
    value = abs(value)
    rupees = int(value)
    fraction = round(value - rupees, 2)
    show_paise = paise if paise is not None else fraction > 0
    digits = str(rupees)
    if len(digits) > 3:
        head, tail = digits[:-3], digits[-3:]
        groups: list[str] = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        digits = ",".join([*groups, tail])
    text = f"₹{digits}"
    if show_paise:
        text += f".{round(fraction * 100):02d}"
    return f"-{text}" if negative else text


def month_label(day: date) -> str:
    return f"{MONTH_NAMES[day.month - 1]} {day.year}"


def day_label(day: date) -> str:
    return f"{day.day} {MONTH_NAMES[day.month - 1]} {day.year}"


def add_month(day: date, n: int = 1) -> date:
    index = day.year * 12 + day.month - 1 + n
    return date(index // 12, index % 12 + 1, 1)


@dataclass(frozen=True)
class Period:
    """A half-open date range ``[start, end)`` of complete months, with its question label."""

    start: date
    end: date
    label: str  # as it appears in the question, e.g. "March 2026" or "Q1 2026 (January to March)"
    keep: str  # the part the paraphraser must keep verbatim, e.g. "March 2026" or "Q1 2026"

    @property
    def months(self) -> int:
        return (self.end.year - self.start.year) * 12 + self.end.month - self.start.month

    def sql(self, column: str) -> str:
        start, end = self.start.isoformat(), self.end.isoformat()
        return f"{column} >= DATE '{start}' AND {column} < DATE '{end}'"


def month_period(day: date) -> Period:
    label = month_label(day)
    return Period(day, add_month(day), label, label)


def range_period(first: date, last: date) -> Period:
    """``first`` to ``last`` inclusive (both month starts)."""
    label = f"{month_label(first)} to {month_label(last)}"
    return Period(first, add_month(last), label, label)


QUARTERS: Final[tuple[Period, ...]] = (
    Period(date(2025, 10, 1), date(2026, 1, 1), "Q4 2025 (October to December)", "Q4 2025"),
    Period(date(2026, 1, 1), date(2026, 4, 1), "Q1 2026 (January to March)", "Q1 2026"),
    Period(date(2026, 4, 1), date(2026, 7, 1), "Q2 2026 (April to June)", "Q2 2026"),
)


def check_period(period: Period) -> None:
    """Decision 2: aggregation windows use complete months only (Oct 2025 - Aug 2026)."""
    if period.start < MONTHS[0] or period.end > WINDOW_END or period.start >= period.end:
        raise ValueError(f"period {period.label} is outside the complete months")


def sql_str(value: str) -> str:
    """A SQL string literal (values come from the builders' own vocabularies)."""
    return "'" + value.replace("'", "''") + "'"


def money(value: Any) -> float:
    return round(float(value or 0), 2)


# ---------------------------------------------------------------------------------------------
# Templates and families
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Template:
    id: str  # "<family>.<variant>", e.g. "t3-cat-spend.a"
    text: str  # str.format pattern over the instance's slots
    intent: str  # what the template tests (shown to the critic and the reviewer)


@dataclass(frozen=True)
class Family:
    id: str
    qtype: QuestionType
    description: str
    templates: tuple[Template, ...]
    v1: tuple[str, ...]  # template ids golden set v1 uses; the rest are reserved for router-train

    def __post_init__(self) -> None:
        ids = [t.id for t in self.templates]
        if len(ids) < 2:
            raise ValueError(f"family {self.id} needs at least two variants")
        if len(set(ids)) != len(ids) or not all(i.startswith(self.id + ".") for i in ids):
            raise ValueError(f"family {self.id}: template ids must be unique '<family>.<x>'")
        if not self.v1 or not set(self.v1) <= set(ids):
            raise ValueError(f"family {self.id}: v1 must name some of its templates")

    def template(self, template_id: str) -> Template:
        return next(t for t in self.templates if t.id == template_id)

    @property
    def reserved(self) -> tuple[str, ...]:
        return tuple(t.id for t in self.templates if t.id not in self.v1)


def family_report(families: Sequence[Family]) -> dict[str, Any]:
    """For ``build_log.json``: every family's templates, which v1 used, which are reserved."""
    return {
        f.id: {
            "description": f.description,
            "v1_templates": list(f.v1),
            "reserved_for_router_train": list(f.reserved),
            "texts": {t.id: t.text for t in f.templates},
        }
        for f in families
    }


def picker(seed: str) -> random.Random:
    """A deterministic RNG per template instance (string seeds hash stably with ``random``)."""
    return random.Random(seed)


# ---------------------------------------------------------------------------------------------
# The inputs: catalog, warehouse, labels, corpus, clauses
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Fact:
    fact_id: str
    field: str
    value: Any
    conditions: str
    source_id: str
    page: int
    quote: str


@dataclass(frozen=True)
class CardInfo:
    card_id: str
    name: str
    issuer: str
    segment: str
    facts: tuple[Fact, ...]

    @property
    def short(self) -> str:
        return SHORT_NAMES.get(self.card_id, self.name)

    @property
    def is_bank(self) -> bool:
        return self.issuer not in NBFC_ISSUERS

    def of(self, field_name: str) -> list[Fact]:
        return [f for f in self.facts if f.field == field_name]

    def one(self, field_name: str) -> Fact | None:
        found = self.of(field_name)
        return found[0] if len(found) == 1 else None


def load_catalog(path: Path) -> list[dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of cards")
    return data


def card_infos(catalog: Sequence[Mapping[str, Any]]) -> dict[str, CardInfo]:
    """Cards with their facts; fact ids are the graph's (``cardpilot.kg.product.fact_ids``)."""
    from cardpilot.kg.product import fact_ids

    out: dict[str, CardInfo] = {}
    for card in catalog:
        card_id = str(card["card_id"])
        facts = list(card.get("facts") or [])
        ids = fact_ids(card_id, facts)
        out[card_id] = CardInfo(
            card_id=card_id,
            name=str(card.get("name", card_id)),
            issuer=str(card.get("issuer", "")),
            segment=str(card.get("segment", "")),
            facts=tuple(
                Fact(
                    fact_id=fid,
                    field=str(f.get("field")),
                    value=f.get("value"),
                    conditions=str(f.get("conditions") or ""),
                    source_id=str((f.get("source") or {}).get("id") or ""),
                    page=int((f.get("source") or {}).get("page") or 0),
                    quote=str((f.get("source") or {}).get("quote") or ""),
                )
                for f, fid in zip(facts, ids, strict=True)
                if f.get("verified", True)
            ),
        )
    return out


def merchant_brand(name: str) -> str:
    """Decision 6: a merchant's brand is its name before " - " (``Swiggy - Instamart``)."""
    return name.split(" - ")[0].strip()


@dataclass
class Kit:
    """Everything the templated builders compute gold from, plus the evidence-id lookups."""

    catalog: list[dict[str, Any]]
    merchants: list[dict[str, Any]]
    warehouse_path: Path
    labels_path: Path
    corpus: Corpus
    clauses: Mapping[str, Any]  # clause key -> ClauseRecord (needs .chunk_ids, .text)
    _cons: dict[str, duckdb.DuckDBPyConnection] = field(default_factory=dict, repr=False)

    @classmethod
    def load(cls, corpus: Corpus | None = None) -> Kit:
        from cardpilot.catalog.build import CARDS_YAML
        from cardpilot.config import get_settings, resolve_path
        from cardpilot.kg.build import regulation_inputs
        from cardpilot.kg.product import load_merchants

        warehouse = resolve_path(get_settings().sql.warehouse_path)
        return cls(
            catalog=load_catalog(CARDS_YAML),
            merchants=load_merchants(warehouse),
            warehouse_path=warehouse,
            labels_path=warehouse.with_name("labels.duckdb"),
            corpus=corpus or Corpus.load(),
            clauses=dict(regulation_inputs().graph.clauses),
        )

    # -- catalog -----------------------------------------------------------------------------

    @cached_property
    def cards(self) -> dict[str, CardInfo]:
        return card_infos(self.catalog)

    @cached_property
    def graph_keys(self) -> frozenset[str]:
        """``<Label>:<key>`` of every product-graph node, plus the regulation clauses."""
        from cardpilot.kg.product import build_product_graph

        graph = build_product_graph(self.catalog, self.merchants)
        keys = {f"Card:{c['card_id']}" for c in graph.cards}
        keys |= {f"Issuer:{i['issuer_id']}" for i in graph.issuers}
        keys |= {f"Network:{n['name']}" for n in graph.networks}
        keys |= {f"Category:{c['name']}" for c in graph.categories}
        keys |= {f"Merchant:{m['merchant_id']}" for m in graph.merchants}
        keys |= {f"RewardRule:{r['fact_id']}" for r in graph.reward_rules}
        keys |= {f"Fee:{r['fact_id']}" for r in graph.fees}
        keys |= {f"Term:{r['fact_id']}" for r in graph.terms}
        keys |= {f"Benefit:{r['fact_id']}" for r in graph.benefits}
        keys |= {f"Clause:{k}" for k in self.clauses}
        return frozenset(keys)

    def has_graph_key(self, key: str) -> bool:
        """``finalize``'s graph-key check: ``key`` is ``<Label>:<key>``."""
        return key in self.graph_keys

    def fact_chunks(self, fact: Fact) -> list[str]:
        """Structural chunks holding a fact's verbatim source quote (its vector evidence)."""
        if not fact.quote or not fact.source_id:
            return []
        return self.corpus.locate(fact.quote, [], [fact.source_id])

    def clause_chunks(self, key: str) -> list[str]:
        record = self.clauses.get(key)
        return list(getattr(record, "chunk_ids", []) or []) if record is not None else []

    # -- warehouse ---------------------------------------------------------------------------

    def _con(self, which: str) -> duckdb.DuckDBPyConnection:
        if which not in self._cons:
            path = self.warehouse_path if which == "warehouse" else self.labels_path
            self._cons[which] = duckdb.connect(str(path), read_only=True)
        return self._cons[which]

    def query(self, sql: str, *, labels: bool = False) -> list[dict[str, Any]]:
        cur = self._con("labels" if labels else "warehouse").execute(sql)
        columns = [d[0] for d in cur.description or []]
        return [dict(zip(columns, row, strict=True)) for row in cur.fetchall()]

    def scalar(self, sql: str) -> Any:
        rows = self.query(sql)
        return next(iter(rows[0].values())) if rows else None

    def close(self) -> None:
        for con in self._cons.values():
            con.close()
        self._cons.clear()

    @cached_property
    def sql_ids(self) -> Callable[[str, str], bool]:
        pk = {
            "users": "user_id",
            "cards": "card_id",
            "user_cards": "user_card_id",
            "merchants": "merchant_id",
            "transactions": "txn_id",
            "statements": "statement_id",
            "statement_lines": "line_id",
            "payments": "payment_id",
        }
        cache: dict[tuple[str, str], bool] = {}

        def exists(table: str, key: str) -> bool:
            if table not in pk:
                return False
            if (table, key) not in cache:
                n = self.scalar(f"SELECT count(*) FROM {table} WHERE {pk[table]} = {sql_str(key)}")
                cache[(table, key)] = bool(n)
            return cache[(table, key)]

        return exists

    def user_cards(self, user_id: str) -> list[dict[str, Any]]:
        return self.query(
            "SELECT user_card_id, card_id, opened_on, billing_day FROM user_cards "
            f"WHERE user_id = {sql_str(user_id)} ORDER BY user_card_id"
        )

    @cached_property
    def user_ids(self) -> list[str]:
        return [r["user_id"] for r in self.query("SELECT user_id FROM users ORDER BY user_id")]


# ---------------------------------------------------------------------------------------------
# Evidence checks beyond finalize (SQL ids; graph ids without the Label prefix bug)
# ---------------------------------------------------------------------------------------------


def check_sql_evidence(candidates: Iterable[Candidate], kit: Kit) -> None:
    """Reject items citing warehouse records that do not exist (``sql:query:`` ids pass)."""
    for c in candidates:
        if c.rejected:
            continue
        missing = []
        for eid in c.evidence_ids:
            parsed = parse_evidence_id(eid)
            if (
                parsed.store == "sql"
                and parsed.namespace != "query"
                and not kit.sql_ids(str(parsed.namespace), parsed.key)
            ):
                missing.append(eid)
        if missing:
            c.reject("postcheck", "NOT_SUPPORTED", f"unknown warehouse records {missing}")


def graph_key_check(kit: Kit) -> Callable[[str], bool]:
    """``finalize`` passes the bare key of a ``kg:<Label>:<key>`` id; look it up under any label."""
    bare = {k.split(":", 1)[1] for k in kit.graph_keys}
    return lambda key: key in bare


def require_kg_ids(c: Candidate, kit: Kit) -> None:
    """Reject an item whose ``kg:`` ids do not name an existing node of that label."""
    missing = [
        eid
        for eid in c.evidence_ids
        if eid.startswith("kg:") and eid.removeprefix("kg:") not in kit.graph_keys
    ]
    if missing:
        c.reject("postcheck", "NOT_SUPPORTED", f"unknown graph nodes {missing}")


# ---------------------------------------------------------------------------------------------
# Paraphrase and critic
# ---------------------------------------------------------------------------------------------


def paraphrase(
    client: LLMClient, qtype: QuestionType, candidates: Sequence[Candidate], stats: CallStats
) -> None:
    """Rewrite every live candidate in batches; keep the template text when a keep-string drops."""
    live = [c for c in candidates if not c.rejected]
    if not live:
        return
    system = prompt("golden_templated_paraphraser_system").render()
    user_prompt = prompt("golden_templated_paraphraser")

    def run(batch: list[Candidate]) -> list[Any]:
        items = "\n\n".join(
            json.dumps(
                {"id": c.local_id, "question": c.question, "keep": c.meta["keep"]},
                ensure_ascii=False,
            )
            for c in batch
        )
        out = structured(
            client,
            "paraphraser",
            system=system,
            user=user_prompt.render(qtype=qtype, items=items),
            schema=PARAPHRASE_SCHEMA,
            stats=stats,
        )
        return list((out or {}).get("items", [])) if isinstance(out, dict) else []

    batches = chunked(live, PARAPHRASE_BATCH)
    results = run_batches(run, batches, workers=client.settings.max_concurrency)
    for batch, result in zip(batches, results, strict=True):
        if isinstance(result, BaseException):
            stats.failed += 1
            for c in batch:
                c.flag("paraphrase_missing")
            continue
        apply_paraphrases(batch, result)


def apply_paraphrases(live: Sequence[Candidate], raw: Sequence[Any]) -> None:
    by_id = {str(i.get("id")): str(i.get("question", "")) for i in raw if isinstance(i, dict)}
    for c in live:
        text = " ".join(by_id.get(c.local_id, "").split())
        if not text:
            c.flag("paraphrase_missing")
            continue
        missing = [k for k in c.meta["keep"] if squash(k) not in squash(text)]
        if missing:
            c.flag("paraphrase_fallback")
            c.meta["paraphrase_rejected"] = {"text": text, "missing": missing}
            continue
        c.meta["paraphrased"] = True
        c.question = text


CONVENTIONS: Final = """\
Conventions every templated item follows (the copilot is told the same ones):
- "Today" is 2026-11-21. Account data covers Oct 2025 - Sep 2026; complete months are
  Oct 2025 - Aug 2026, and aggregation questions use only complete months.
- Quarters are calendar quarters (Q1 = January-March).
- "Spend" means card spend net of refunds; "gross" spend counts purchases only.
- Fee totals say explicitly whether GST is included; card fees in the catalog exclude GST.
- Card questions are about the 15 cards the copilot covers; a card whose documents do not state
  a fact is unknown for it (not zero) and is left out of the answer set.
- Reward rules: a rule naming merchants applies only at those merchants (a merchant's brand is
  its name before " - "), even where the card excludes the category; rules sharing a cap group
  share one cap. Points and miles are compared in rupees only with the card's stated point
  value; cards without one are left out of rupee comparisons, and the question says so.
- What-if questions state their reading explicitly (e.g. "if all of that spend had been on that
  card").
- SBI Card is an NBFC: no item asks whether an SBI card's charge complied with RBI rules."""


def critic_context(qtype: QuestionType) -> str:
    return (
        f"{CONVENTIONS}\n\nThe gold value of every {qtype} item was computed by code from the "
        "verified card catalog and the cardholder's warehouse records; `computation` says how. "
        "Do not redo the arithmetic. Judge the question against its template text and the "
        "computation."
    )


def _critic_view(c: Candidate) -> str:
    return render_for_critic(
        c,
        {
            "template": c.template_id,
            "template_intent": c.meta.get("template_intent"),
            "template_text": c.meta.get("template_text"),
            "computation": c.meta.get("computation"),
        },
    )


def critic_review(
    client: LLMClient, qtype: QuestionType, candidates: Sequence[Candidate], stats: CallStats
) -> None:
    critique(
        client,
        qtype,
        [(critic_context(qtype), candidates)],
        render=_critic_view,
        batch_size=CRITIC_BATCH,
        stats=stats,
    )


PROMPT_NAMES: Final = (
    "golden_templated_paraphraser_system",
    "golden_templated_paraphraser",
    "golden_critic_system",
    "golden_critic",
)


def run_llm_steps(
    client: LLMClient | None,
    qtype: QuestionType,
    candidates: Sequence[Candidate],
    stats: CallStats,
    *,
    critic: bool = True,
) -> None:
    """Paraphrase, then (optionally) the critic. ``client=None`` keeps the template texts."""
    if client is None:
        for c in candidates:
            c.flag("not_paraphrased")
        return
    try:
        paraphrase(client, qtype, candidates, stats)
        if critic:
            critic_review(client, qtype, candidates, stats)
    except QuotaPausedError:
        raise
    ids = prompt_ids(*PROMPT_NAMES, f"golden_critic_rules_{qtype.lower()}")
    roles = {r: client.settings.role(r).model_dump() for r in ("paraphraser", "critic")}
    for c in candidates:
        c.meta["prompts"] = ids
        c.meta["roles"] = roles


def finish(qtype: QuestionType, candidates: Sequence[Candidate], kit: Kit) -> DraftResult:
    """Deterministic post-checks (graph and SQL ids, schema, near-duplicates) and the split."""
    for c in candidates:
        if not c.rejected:
            require_kg_ids(c, kit)
    check_sql_evidence(candidates, kit)
    ordered = sorted(candidates, key=lambda c: (c.rejected, c.local_id))
    return finalize(qtype, ordered, kit.corpus, graph_keys=graph_key_check(kit), leak_check=False)


# ---------------------------------------------------------------------------------------------
# Near-duplicates against the text-to-SQL few-shot bank and the other drafts (decision 4)
# ---------------------------------------------------------------------------------------------


def reference_questions(draft_dir: Path | None, own_type: QuestionType) -> list[tuple[str, str]]:
    """(label, question) pairs every new item is checked against: the SQL few-shot bank and the
    kept items of the other draft files."""
    from cardpilot.retrieval.sql import load_examples

    refs = [(f"sql_examples[{n}]", ex.question) for n, ex in enumerate(load_examples().examples)]
    if draft_dir is not None and draft_dir.exists():
        from cardpilot.evaluation.schema import load_golden

        for path in sorted(draft_dir.glob("t*.jsonl")):
            if path.stem.upper() == own_type:
                continue
            refs.extend((f"{path.stem}:{i.qid}", i.question) for i in load_golden(path))
    return refs


def reject_reference_duplicates(
    candidates: Iterable[Candidate], refs: Sequence[tuple[str, str]], threshold: float = 0.6
) -> None:
    """Reject items that match a reference question (same normalised text or content-token
    Jaccard ≥ ``threshold``; stricter than the in-type 0.7 because a few-shot twin leaks SQL)."""
    from cardpilot.evaluation.golden.draft import jaccard, normalize_question

    for c in candidates:
        if c.rejected:
            continue
        texts = {c.question, str(c.meta.get("template_text") or c.question)}
        twin = next(
            (
                (label, text)
                for label, text in refs
                for q in texts
                if normalize_question(q) == normalize_question(text)
                or jaccard(q, text) >= threshold
            ),
            None,
        )
        if twin is not None:
            c.reject("dedupe", "DUPLICATE", f"near-duplicate of {twin[0]}: {twin[1]}")


def ids_compact(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(v for v in values if v))


_WS = re.compile(r"\s+")


def one_line(text: str) -> str:
    return _WS.sub(" ", text).strip()
