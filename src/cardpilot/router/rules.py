"""A7 keyword-rules router: a deterministic baseline (no LLM, no model).

It combines the entity linker's spans (dictionary and fuzzy stages only) with keyword lists:

* **sql**: the question is about the cardholder's own records: a first-person account phrase
  ("how much did I spend", "was I charged", "my statement", "my transactions", "which of my
  cards") and a cardholder is selected.
* **graph**: card attributes, comparisons and rewards: a linked card, issuer, network, benefit,
  merchant or spend category (merchants and categories only when the question is not already a
  sql question), a linked fee when a card or issuer is named, or comparison / reward words
  ("which cards", "which of my cards", "compare", "best card", "cashback", "lounge" ...).
* **vector**: rules and procedures: a linked regulation, clause or regulation topic (a topic
  only when neither sql nor graph fired: "my statement" or "rewards on Zomato" are not rule
  questions), or rule words ("RBI", "allowed", "must", "can the bank", "how do I" ...).
* **temporal** (graph + vector): change words ("what changed", "amended", "in force",
  "since when", "new rules") or a date span with a "from"/"until" relation, or a date after the
  as-of year. Neither counts inside a question about the cardholder's own records (a spend
  period, "how did my spend change").
* nothing matched: vector.

Stores come out in a fixed order of evidence (sql, graph, vector) and the router never marks a
question out of scope: that is left to synthesis, which abstains on insufficient evidence.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date
from typing import Any, Final, Protocol

from cardpilot.agent.state import Store
from cardpilot.router.base import RouteDecision


class Linker(Protocol):
    def link(self, text: str, *, use_embedding: bool = True) -> Sequence[Any]: ...


def _rx(*patterns: str) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{p})" for p in patterns), re.IGNORECASE)


_ACCOUNT_NOUNS: Final = (
    r"statements?|transactions?|spend|spends|spending|payments?|bills?|purchases?|dues?|"
    r"balance|outstanding|reward points|points|cashback|fees|charges|interest|refunds?"
)

SQL_PATTERNS: Final = _rx(
    r"\bhow (?:much|many)\b[^?]*\b(?:i|my|me)\b",
    rf"\bmy (?:\w+ ){{0,3}}(?:{_ACCOUNT_NOUNS})\b",
    r"\b(?:did|have|was|were|am) i (?:\w+ )?(?:spend|spent|pay|paid|charged|billed|earn|earned|"
    r"get|got|buy|bought|use|used|make|made|receive|received)\b",
    r"\bwhich of my cards?\b",
    r"\bmy (?:top|biggest|largest|highest|most|latest|last|recent)\b",
    r"\b(?:i|we) (?:spent|was charged|were charged|got charged)\b",
)

VECTOR_PATTERNS: Final = _rx(
    r"\brbi\b",
    r"\breserve bank\b",
    r"\bregulat\w*",
    r"\b(?:master )?directions?\b",
    r"\bcirculars?\b",
    r"\brules?\b",
    r"\b(?:allowed|permitted|entitled|obliged|mandatory|required|prohibited|illegal|legal)\b",
    r"\bmust\b",
    r"\bright to\b",
    r"\b(?:can|could|may|should|will) (?:the|my|a|an) (?:bank|issuer|card issuer|lender|"
    r"recovery agent|agent|card company)\b",
    r"\bhow (?:do|can|should|would) i\b",
    r"\b(?:procedure|process|steps)\b",
    r"\b(?:grievance|complain\w*|ombudsman|dispute\w*)\b",
    r"\bkyc\b",
    r"\b(?:terms and conditions|t&cs?|mitc)\b",
    r"\baccording to\b",
    r"\bwhat does (?:the )?\w+ say\b",
    r"\bwhat happens (?:if|when)\b",
    r"\bpolic(?:y|ies)\b",
    r"\b(?:clause|para(?:graph)?)\b",
)

GRAPH_PATTERNS: Final = _rx(
    r"\bcompar\w*",
    r"\b(?:vs\.?|versus)\b",
    r"\bwhich (?:\w+ )?cards?\b",
    r"\bwhich of my cards?\b",
    r"\bshould i (?:have )?used?\b",
    r"\bbest (?:\w+ )?cards?\b",
    r"\bcards? (?:that|with|which|having|offering|giving)\b",
    r"\breward (?:rate|rules?|points?)\b",
    r"\b(?:cashback|lounge|milestone|accelerated)\b",
    r"\b(?:annual|joining|renewal) fee\b",
    r"\bfee schedule\b",
    r"\b(?:forex|markup|mark-up)\b",
    r"\b(?:network|visa|mastercard|rupay|amex|american express|diners)\b",
    r"\b(?:benefits?|features?|perks?)\b",
)

TEMPORAL_PATTERNS: Final = _rx(
    r"\bchang(?:e|es|ed|ing)\b",
    r"\bamend\w*",
    r"\bin force\b",
    r"\beffective\b",
    r"\b(?:since|from) when\b",
    r"\bnew (?:rules?|directions?|regulations?|norms?)\b",
    r"\b(?:old|older|previous|earlier|former) (?:rules?|directions?|regulations?|version)\b",
    r"\bsupersed\w*",
    r"\breplac(?:e|ed|es)\b",
    r"\bno longer\b",
    r"\bany ?more\b",
    r"\bbefore (?:the )?(?:new|20\d\d)\b",
    r"\bversions?\b",
)

GRAPH_ENTITY_KINDS: Final = frozenset({"card", "issuer", "network", "benefit"})
SQL_SHARED_KINDS: Final = frozenset({"merchant", "category"})  # graph only without a sql signal
VECTOR_ENTITY_KINDS: Final = frozenset({"regulation", "clause", "topic"})
TEMPORAL_RELATIONS: Final = frozenset({"from", "until", "since", "before", "after"})


class KeywordRouter:
    """Deterministic rules over linked entities and keywords; thread-safe."""

    name = "rules"

    def __init__(self, linker: Linker, *, as_of: date) -> None:
        self.linker = linker
        self.as_of = as_of

    def signals(self, question: str, *, user_id: str | None) -> dict[str, list[str]]:
        """Why each store fired (for the trace and the tests)."""
        spans = list(self.linker.link(question, use_embedding=False))
        kinds = {str(s.kind) for s in spans}
        why: dict[str, list[str]] = {"sql": [], "graph": [], "vector": [], "temporal": []}

        if (m := SQL_PATTERNS.search(question)) and user_id is not None:
            why["sql"].append(f"account phrase {m.group(0)!r}")
        sql_question = bool(why["sql"]) or bool(SQL_PATTERNS.search(question))

        for kind in sorted(kinds & GRAPH_ENTITY_KINDS):
            why["graph"].append(f"{kind} entity")
        if not sql_question:
            for kind in sorted(kinds & SQL_SHARED_KINDS):
                why["graph"].append(f"{kind} entity")
        if m := GRAPH_PATTERNS.search(question):
            why["graph"].append(f"attribute/comparison word {m.group(0)!r}")
        elif "fee" in kinds and kinds & {"card", "issuer"}:
            why["graph"].append("fee of a named card")

        for kind in sorted(kinds & VECTOR_ENTITY_KINDS):
            # A topic alone is ambiguous ("my statement", "rewards on Zomato"): it counts only
            # when the question is neither about own records nor about card attributes.
            if kind != "topic" or not (sql_question or why["graph"]):
                why["vector"].append(f"{kind} entity")
        if m := VECTOR_PATTERNS.search(question):
            why["vector"].append(f"rule word {m.group(0)!r}")

        if not sql_question:  # a period inside a question about own records is not temporal
            if m := TEMPORAL_PATTERNS.search(question):
                why["temporal"].append(f"change word {m.group(0)!r}")
            for span in spans:
                if span.kind != "date":
                    continue
                relation = (getattr(span, "meta", {}) or {}).get("relation")
                year = _year(str(span.id))
                if relation in TEMPORAL_RELATIONS:
                    why["temporal"].append(f"date {span.text!r} ({relation})")
                elif year is not None and year > self.as_of.year:
                    why["temporal"].append(f"future date {span.text!r}")
        return why

    def route(self, question: str, *, user_id: str | None = None) -> RouteDecision:
        why = self.signals(question, user_id=user_id)
        stores: list[Store] = []
        if why["sql"]:
            stores.append("sql")
        if why["graph"] or why["temporal"]:
            stores.append("graph")
        if why["vector"] or why["temporal"]:
            stores.append("vector")
        if not stores:
            stores = ["vector"]
            rationale = "no rule matched; default to passages"
        else:
            rationale = "; ".join(
                f"{store}: {', '.join(reasons)}" for store, reasons in why.items() if reasons
            )
        return RouteDecision(stores=stores, rationale=rationale)


def _year(text: str) -> int | None:
    match = re.match(r"(\d{4})", text)
    return int(match.group(1)) if match else None


__all__ = [
    "GRAPH_PATTERNS",
    "SQL_PATTERNS",
    "TEMPORAL_PATTERNS",
    "VECTOR_PATTERNS",
    "KeywordRouter",
    "Linker",
]
