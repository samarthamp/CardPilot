"""Deterministic scorers and metrics (without the LLM judge).

* **Retrieval**: recall@k, precision@k, reciprocal rank (MRR = its mean), nDCG@k with binary or
  graded relevance, evidence hit rate.
* **Answer**: one scorer per gold ``value_type`` (number within tolerance, set F1 / exact set,
  bool, categorical text, date) plus abstention; free-text items return ``correct=None`` (the
  judge's job). Abstention precision/recall.
* **Routing**: exact-set accuracy and per-store precision/recall.
* **System**: calls, tokens, notional $, cost per correct answer, latency p50/p95.
* **Citation precision**.

**Evidence matching and resolvers.** A retrieved or cited id matches gold evidence when it *is* a
gold id or when a ``resolver`` maps it to one. Resolvers bridge equivalent ids, e.g. a
``kg:Clause:…`` node to the ``chunk:…`` it was built from, or a fixed-size chunk to the
structural chunks it overlaps (gold T1 evidence is structural). In ranked metrics each gold id is
credited once, at the first rank that covers it.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict

from cardpilot.agent.state import STORES, Answer, Store

from .schema import Gold, GoldenItem, QuestionType, ResultRecord

Resolver = Callable[[str], Iterable[str]]
Relevance = Collection[str] | Mapping[str, float]

DEFAULT_ABS_TOLERANCE: Final = 0.01  # absolute floor for numbers near zero (one paisa / 0.01 pt)

# ---------------------------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------------------------


def _dedupe(ids: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(ids))


def _gains(relevant: Relevance) -> dict[str, float]:
    """Gold id → gain (1.0 for a plain collection); non-positive grades are not relevant."""
    if isinstance(relevant, Mapping):
        return {k: float(v) for k, v in relevant.items() if float(v) > 0}
    return dict.fromkeys(relevant, 1.0)


def _covered(item: str, gold: Collection[str], resolver: Resolver | None) -> set[str]:
    """The gold ids an evidence id stands for (itself and whatever it resolves to)."""
    hits = {item} if item in gold else set()
    if resolver is not None:
        hits.update(r for r in resolver(item) if r in gold)
    return hits


def _top_k(retrieved: Sequence[str], k: int | None) -> list[str]:
    if k is not None and k < 1:
        raise ValueError("k must be >= 1")
    ranked = _dedupe(retrieved)  # a repeated id counts once, at its first rank
    return ranked if k is None else ranked[:k]


def _require(gains: Mapping[str, float]) -> None:
    if not gains:
        raise ValueError("no relevant (gold) evidence ids: the metric is undefined")


def recall_at_k(
    retrieved: Sequence[str], relevant: Relevance, k: int, *, resolver: Resolver | None = None
) -> float:
    """|gold ids covered by the top k| / |gold ids|."""
    gains = _gains(relevant)
    _require(gains)
    covered: set[str] = set()
    for item in _top_k(retrieved, k):
        covered |= _covered(item, gains, resolver)
    return len(covered) / len(gains)


def precision_at_k(
    retrieved: Sequence[str], relevant: Relevance, k: int, *, resolver: Resolver | None = None
) -> float:
    """|top-k items that cover some gold id| / k (trec_eval convention: the denominator is k
    even when fewer than k items were retrieved)."""
    gains = _gains(relevant)
    _require(gains)
    hits = sum(bool(_covered(item, gains, resolver)) for item in _top_k(retrieved, k))
    return hits / k


def reciprocal_rank(
    retrieved: Sequence[str],
    relevant: Relevance,
    k: int | None = None,
    *,
    resolver: Resolver | None = None,
) -> float:
    """1 / rank of the first item covering a gold id (0 if none in the top k); MRR is the mean."""
    gains = _gains(relevant)
    _require(gains)
    for rank, item in enumerate(_top_k(retrieved, k), 1):
        if _covered(item, gains, resolver):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved: Sequence[str], relevant: Relevance, k: int, *, resolver: Resolver | None = None
) -> float:
    """nDCG@k = DCG@k / IDCG@k with linear gains, DCG = Σ_i gain_i / log2(i + 1) (as in
    ``sklearn.metrics.ndcg_score``).

    ``relevant`` is a collection (binary relevance) or a mapping id → grade (graded). An item's
    gain is the largest grade among the gold ids it newly covers, so each gold id is credited
    once; the ideal ranking puts the gold grades in descending order. Capped at 1.
    """
    gains = _gains(relevant)
    _require(gains)
    credited: set[str] = set()
    dcg = 0.0
    for rank, item in enumerate(_top_k(retrieved, k), 1):
        new = _covered(item, gains, resolver) - credited
        if new:
            credited |= new
            dcg += max(gains[g] for g in new) / math.log2(rank + 1)
    ideal = sorted(gains.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(rank + 1) for rank, g in enumerate(ideal, 1))
    return min(1.0, dcg / idcg)


def evidence_hit(
    retrieved: Sequence[str],
    relevant: Relevance,
    k: int | None = None,
    *,
    resolver: Resolver | None = None,
) -> bool:
    """Whether any gold evidence id is among the (top-k) retrieved ids."""
    gains = _gains(relevant)
    _require(gains)
    return any(_covered(item, gains, resolver) for item in _top_k(retrieved, k))


def retrieval_scores(
    retrieved: Sequence[str],
    relevant: Relevance,
    ks: Sequence[int] = (1, 5, 10),
    *,
    resolver: Resolver | None = None,
) -> dict[str, float]:
    """``recall@k``, ``precision@k``, ``ndcg@k`` and ``hit@k`` per k; ``mrr`` over the list."""
    out: dict[str, float] = {}
    for k in ks:
        out[f"recall@{k}"] = recall_at_k(retrieved, relevant, k, resolver=resolver)
        out[f"precision@{k}"] = precision_at_k(retrieved, relevant, k, resolver=resolver)
        out[f"ndcg@{k}"] = ndcg_at_k(retrieved, relevant, k, resolver=resolver)
        out[f"hit@{k}"] = float(evidence_hit(retrieved, relevant, k, resolver=resolver))
    out["mrr"] = reciprocal_rank(retrieved, relevant, resolver=resolver)
    return out


# ---------------------------------------------------------------------------------------------
# Normalisation and coercion
# ---------------------------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """NFKC, casefold, ``&`` → ``and``, punctuation → space, whitespace collapsed."""
    text = unicodedata.normalize("NFKC", text).casefold().replace("&", " and ")
    text = re.sub(r"[^\w\s]|_", " ", text)
    return " ".join(text.split())


class AliasMap:
    """Maps surface forms to a canonical name, after :func:`normalize_text`.

    Built from ``{canonical: [aliases…]}``, e.g. ``{"hdfc-millennia": ["HDFC Millennia",
    "Millennia", "HDFC Millenia"]}`` (card ids from the catalog). Unknown strings map to their
    normalised self. An alias claimed by two canonical names is an error. A leading "the" is
    ignored when the rest is a known form ("The HDFC Millennia card"). The catalog map is
    :func:`cardpilot.evaluation.aliases.build_alias_map`.
    """

    def __init__(self, aliases: Mapping[str, Iterable[str]] | None = None) -> None:
        self._map: dict[str, str] = {}
        for canonical, names in (aliases or {}).items():
            target = normalize_text(canonical)
            for name in (canonical, *names):
                key = normalize_text(name)
                if self._map.get(key, target) != target:
                    raise ValueError(f"alias {name!r} maps to two names")
                self._map[key] = target

    def canonical(self, text: str) -> str:
        key = normalize_text(text)
        if key not in self._map and key.startswith("the "):
            rest = key[4:]
            if rest in self._map:
                return self._map[rest]
        return self._map.get(key, key)

    def digest(self) -> str:
        """sha256 of the (form, canonical) pairs: identifies the map in a summary."""
        payload = "\n".join(f"{k}\t{v}" for k, v in sorted(self._map.items()))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def __len__(self) -> int:
        return len(self._map)


_NO_ALIASES: Final = AliasMap()

_MULTIPLIERS: Final[dict[str, float]] = {
    "lakh": 1e5,
    "lakhs": 1e5,
    "lac": 1e5,
    "lacs": 1e5,
    "crore": 1e7,
    "crores": 1e7,
}
_NUMBER: Final = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:\s*(lakhs?|lacs?|crores?)\b)?")


def coerce_number(value: object) -> float | None:
    """A number from a value or a short string (``"₹1,23,456.50"``, ``"2.5%"``, ``"1.2 lakh"``).

    Strings with zero or several numbers give ``None``, as do booleans and non-finite floats.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        number = float(value)
        return number if math.isfinite(number) else None
    if not isinstance(value, str):
        return None
    text = unicodedata.normalize("NFKC", value).casefold().replace("−", "-")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)  # thousands separators, Indian or Western
    matches = list(_NUMBER.finditer(text))
    if len(matches) != 1:
        return None
    match = matches[0]
    unit = match.group(1)
    number = float(match.group(0)[: match.start(1) - match.start()] if unit else match.group(0))
    return number * _MULTIPLIERS[unit] if unit else number


def coerce_set(value: object) -> list[str] | None:
    """Items from a list, or from a string split on commas, semicolons and newlines."""
    if isinstance(value, list):
        items = [str(v) for v in value]
    elif isinstance(value, str):
        items = re.split(r"[,;\n]", value)
        items = [re.sub(r"^\s*and\s+", "", i, flags=re.IGNORECASE) for i in items]
    else:
        return None
    return [i for i in items if normalize_text(i)]


_TRUE: Final = {"true", "yes", "y", "correct"}
_FALSE: Final = {"false", "no", "n", "incorrect"}


def coerce_bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = normalize_text(value)
        if text in _TRUE:
            return True
        if text in _FALSE:
            return False
    return None


_DATE_FORMATS: Final = (
    "%d %B %Y",
    "%d %b %Y",
    "%B %d %Y",
    "%b %d %Y",
    "%d/%m/%Y",  # Indian day-first order
    "%d-%m-%Y",
    "%d.%m.%Y",
)


def coerce_date(value: object) -> date | None:
    """A date from a date, a datetime or an ISO ``YYYY-MM-DD…`` string; else ``None``."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not re.match(r"\d{4}-\d{2}-\d{2}", text):
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _coerce_date_loose(value: str) -> date | None:
    text = re.sub(r"(?<=\d)(st|nd|rd|th)\b", "", value.strip(), flags=re.IGNORECASE)
    text = " ".join(text.replace(",", " ").split())
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def parse_date(value: object) -> date | None:
    """:func:`coerce_date`, falling back to human formats: ``1 April 2027``, ``April 1, 2027``,
    ``1st Apr 2027``, ``01/04/2027`` (day first)."""
    parsed = coerce_date(value)
    if parsed is None and isinstance(value, str):
        parsed = _coerce_date_loose(value)
    return parsed


# ---------------------------------------------------------------------------------------------
# Answer scoring
# ---------------------------------------------------------------------------------------------


class Score(BaseModel):
    """One item's answer score. ``correct=None`` means the judge must decide (free text)."""

    model_config = ConfigDict(frozen=True)

    correct: bool | None
    partial: float  # in [0, 1]: set F1 for sets, else 1.0/0.0 (0.0 while pending)
    detail: dict[str, Any]

    @property
    def needs_judge(self) -> bool:
        return self.correct is None


def _binary(ok: bool, **detail: Any) -> Score:
    return Score(correct=ok, partial=1.0 if ok else 0.0, detail=detail)


def score_number(
    pred: object,
    gold: float,
    *,
    rel_tol: float = 0.005,
    abs_tol: float = DEFAULT_ABS_TOLERANCE,
) -> Score:
    """Correct iff |pred − gold| ≤ max(rel_tol · |gold|, abs_tol). Strings are parsed with
    :func:`coerce_number`; the absolute floor keeps gold values at or near zero scoreable."""
    number = coerce_number(pred)
    if number is None:
        return _binary(False, reason="unparseable_number", pred=repr(pred), gold=gold)
    error = abs(number - gold)
    tol = max(rel_tol * abs(gold), abs_tol)
    return _binary(
        error <= tol,
        pred=number,
        gold=gold,
        abs_err=error,
        rel_err=error / abs(gold) if gold else None,
        tol=tol,
    )


def score_set(pred: object, gold: Sequence[str], *, aliases: AliasMap | None = None) -> Score:
    """Exact-set match after normalisation and aliasing; ``partial`` is the set F1."""
    alias = aliases or _NO_ALIASES
    items = coerce_set(pred)
    if items is None:
        return _binary(False, reason="not_a_set", pred=repr(pred))
    p = {alias.canonical(i) for i in items}
    g = {alias.canonical(i) for i in gold if normalize_text(i)}
    tp = len(p & g)
    precision = tp / len(p) if p else (1.0 if not g else 0.0)
    recall = tp / len(g) if g else (1.0 if not p else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Score(
        correct=p == g,
        partial=f1,
        detail={
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "missing": sorted(g - p),
            "extra": sorted(p - g),
        },
    )


def score_bool(pred: object, gold: bool) -> Score:
    value = coerce_bool(pred)
    if value is None:
        return _binary(False, reason="not_a_bool", pred=repr(pred), gold=gold)
    return _binary(value == gold, pred=value, gold=gold)


def score_categorical(pred: object, gold: str, *, aliases: AliasMap | None = None) -> Score:
    """Exact match of short categorical answers (a card, a category, a verdict) after
    normalisation and aliasing."""
    alias = aliases or _NO_ALIASES
    if not isinstance(pred, str):
        return _binary(False, reason="not_text", pred=repr(pred), gold=gold)
    p, g = alias.canonical(pred), alias.canonical(gold)
    return _binary(p == g, pred=p, gold=g)


def score_date(pred: object, gold: str) -> Score:
    value, target = parse_date(pred), date.fromisoformat(gold)
    if value is None:
        return _binary(False, reason="unparseable_date", pred=repr(pred), gold=gold)
    return _binary(value == target, pred=value.isoformat(), gold=gold)


def score_answer(
    answer: Answer | None,
    gold: Gold,
    *,
    aliases: AliasMap | None = None,
    abs_tol: float = DEFAULT_ABS_TOLERANCE,
    missing_value: Literal["incorrect", "judge"] = "incorrect",
) -> Score:
    """Score a structured answer against a gold label.

    * No answer (the run failed) → incorrect.
    * Abstain items (T6): correct iff the answer abstained. Answerable items: an abstention is
      incorrect.
    * Otherwise by ``value_type``: number / set / bool / date / text with a gold value
      (categorical) are deterministic; text without a gold value → ``correct=None`` (judge).
    * An answerable item whose answer has ``value=None`` is incorrect (the answer contract was
      not met), or sent to the judge with ``missing_value="judge"``.
    """
    if answer is None:
        return _binary(False, reason="no_answer")
    if gold.abstain:
        return _binary(answer.abstained, reason="abstain_item", abstained=answer.abstained)
    if answer.abstained:
        return _binary(False, reason="abstained_on_answerable")
    vt, gv, pv = gold.value_type, gold.value, answer.value
    if vt == "text" and gv is None:
        return Score(correct=None, partial=0.0, detail={"reason": "free_text"})
    if pv is None:
        if missing_value == "judge":
            return Score(correct=None, partial=0.0, detail={"reason": "missing_value"})
        return _binary(False, reason="missing_value")
    if vt == "number" and isinstance(gv, int | float) and not isinstance(gv, bool):
        return score_number(pv, float(gv), rel_tol=gold.rel_tolerance, abs_tol=abs_tol)
    if vt == "set" and isinstance(gv, list):
        return score_set(pv, gv, aliases=aliases)
    if vt == "bool" and isinstance(gv, bool):
        return score_bool(pv, gv)
    if vt == "date" and isinstance(gv, str):
        return score_date(pv, gv)
    if vt == "text" and isinstance(gv, str):
        return score_categorical(pv, gv, aliases=aliases)
    raise ValueError(f"gold value {gv!r} does not fit value_type {vt!r}")  # Gold validates this


@dataclass(frozen=True)
class AbstentionScores:
    """Abstention as a detection task: positives are the gold-unanswerable items."""

    precision: float | None  # of the abstentions, the share on unanswerable items
    recall: float | None  # of the unanswerable items, the share abstained on
    f1: float | None
    n_abstained: int
    n_unanswerable: int


def abstention_scores(abstained: Sequence[bool], unanswerable: Sequence[bool]) -> AbstentionScores:
    if len(abstained) != len(unanswerable):
        raise ValueError("length mismatch")
    tp = sum(a and u for a, u in zip(abstained, unanswerable, strict=True))
    n_a, n_u = sum(abstained), sum(unanswerable)
    precision = tp / n_a if n_a else None
    recall = tp / n_u if n_u else None
    f1 = _f1(precision, recall)
    return AbstentionScores(precision, recall, f1, n_a, n_u)


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


# ---------------------------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StoreScores:
    tp: int
    fp: int
    fn: int
    precision: float | None  # None when the store was never predicted
    recall: float | None  # None when the store is never gold
    f1: float | None


@dataclass(frozen=True)
class RoutingScores:
    n: int
    exact_set_accuracy: float
    per_store: dict[Store, StoreScores]


def routing_scores(
    predicted: Sequence[Collection[str]], gold: Sequence[Collection[str]]
) -> RoutingScores:
    """Exact-set accuracy (predicted stores == gold stores) and per-store precision/recall."""
    if len(predicted) != len(gold):
        raise ValueError("length mismatch")
    if not gold:
        raise ValueError("no items")
    exact = sum(set(p) == set(g) for p, g in zip(predicted, gold, strict=True))
    per_store: dict[Store, StoreScores] = {}
    for store in STORES:
        tp = sum(store in p and store in g for p, g in zip(predicted, gold, strict=True))
        fp = sum(store in p and store not in g for p, g in zip(predicted, gold, strict=True))
        fn = sum(store not in p and store in g for p, g in zip(predicted, gold, strict=True))
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        per_store[store] = StoreScores(tp, fp, fn, precision, recall, _f1(precision, recall))
    return RoutingScores(len(gold), exact / len(gold), per_store)


# ---------------------------------------------------------------------------------------------
# Citations
# ---------------------------------------------------------------------------------------------


def citation_precision(
    citations: Sequence[str], gold: Collection[str], *, resolver: Resolver | None = None
) -> float | None:
    """Share of (distinct) cited ids that are gold evidence or resolve to it; ``None`` when
    nothing is cited."""
    cited = _dedupe(citations)
    if not cited:
        return None
    return sum(bool(_covered(c, gold, resolver)) for c in cited) / len(cited)


# ---------------------------------------------------------------------------------------------
# System
# ---------------------------------------------------------------------------------------------


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (q in [0, 1]); 0.0 for an empty list. Same rule as
    ``cardpilot.llm.ledger.percentile``: the element at index round(q · (n − 1)) of the sorted
    list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


@dataclass(frozen=True)
class SystemMetrics:
    n: int
    n_errors: int
    n_correct: int
    n_pending: int  # scores still waiting for the judge (counted as not correct)
    mean_llm_calls: float
    mean_tokens_in: float
    mean_tokens_out: float
    mean_cache_read: float
    mean_cache_write: float
    mean_notional_usd: float
    total_notional_usd: float
    cost_per_correct_usd: float | None  # total notional $ / correct answers
    latency_total_p50: float
    latency_total_p95: float
    latency_retrieval_p50: float
    latency_retrieval_p95: float
    latency_llm_p50: float
    latency_llm_p95: float


def system_metrics(
    records: Sequence[ResultRecord], correct: Mapping[str, bool | None]
) -> SystemMetrics:
    """Per-question cost and latency for one arm. ``correct`` maps qid → the item's verdict;
    cost per correct answer divides the arm's total notional $ by its correct answers (cost per
    *successful* task), so failed and wrong answers still count as spend."""
    if not records:
        raise ValueError("no records")
    n = len(records)
    verdicts = [correct.get(r.qid) for r in records]
    n_correct = sum(v is True for v in verdicts)
    total = sum(r.notional_usd for r in records)

    def mean(values: Iterable[float]) -> float:
        return sum(values) / n

    lat_total = [r.latency_ms.total for r in records]
    lat_ret = [r.latency_ms.retrieval for r in records]
    lat_llm = [r.latency_ms.llm for r in records]
    return SystemMetrics(
        n=n,
        n_errors=sum(bool(r.error) for r in records),
        n_correct=n_correct,
        n_pending=sum(v is None for v in verdicts),
        mean_llm_calls=mean(r.llm_calls for r in records),
        mean_tokens_in=mean(r.tokens.in_ for r in records),
        mean_tokens_out=mean(r.tokens.out for r in records),
        mean_cache_read=mean(r.tokens.cache_read for r in records),
        mean_cache_write=mean(r.tokens.cache_write for r in records),
        mean_notional_usd=total / n,
        total_notional_usd=total,
        cost_per_correct_usd=total / n_correct if n_correct else None,
        latency_total_p50=percentile(lat_total, 0.5),
        latency_total_p95=percentile(lat_total, 0.95),
        latency_retrieval_p50=percentile(lat_ret, 0.5),
        latency_retrieval_p95=percentile(lat_ret, 0.95),
        latency_llm_p50=percentile(lat_llm, 0.5),
        latency_llm_p95=percentile(lat_llm, 0.95),
    )


# ---------------------------------------------------------------------------------------------
# One record against its golden item
# ---------------------------------------------------------------------------------------------


class ItemScore(BaseModel):
    """Everything deterministic about one (record, golden item) pair."""

    model_config = ConfigDict(frozen=True)

    exp: str
    arm: str
    qid: str
    type: QuestionType
    score: Score
    abstained: bool | None  # None when there is no answer
    retrieval: dict[str, float] | None  # None when the item has no gold evidence
    citation_precision: float | None
    route_exact: bool | None  # None when the arm does not route


def score_item(
    item: GoldenItem,
    record: ResultRecord,
    *,
    aliases: AliasMap | None = None,
    resolver: Resolver | None = None,
    ks: Sequence[int] = (1, 5, 10),
    abs_tol: float = DEFAULT_ABS_TOLERANCE,
) -> ItemScore:
    if item.qid != record.qid:
        raise ValueError(f"qid mismatch: {item.qid} vs {record.qid}")
    gold = item.gold
    answer = record.answer
    return ItemScore(
        exp=record.exp,
        arm=record.arm,
        qid=item.qid,
        type=item.type,
        score=score_answer(answer, gold, aliases=aliases, abs_tol=abs_tol),
        abstained=None if answer is None else answer.abstained,
        retrieval=(
            retrieval_scores(record.evidence_ids, gold.evidence_ids, ks, resolver=resolver)
            if gold.evidence_ids
            else None
        ),
        citation_precision=(
            citation_precision(answer.citations, gold.evidence_ids, resolver=resolver)
            if answer is not None and gold.evidence_ids
            else None
        ),
        route_exact=None if record.route is None else set(record.route) == set(gold.stores),
    )
