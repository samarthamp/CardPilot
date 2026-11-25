"""A8 oracle router: the golden set's own store labels (the upper bound for routing).

Each golden item's ``gold.stores`` names the stores holding its gold evidence; T6 items have
none, so the oracle marks them out of scope and the workflow abstains without retrieval.
Questions are matched by text (whitespace-normalised, and also in PII-redacted form, since the
workflow routes the redacted question). When the same text occurs more than once with different
labels, the asking user disambiguates (``meta.user_id``); a question not in the golden set
raises, because a silent fallback would make the "upper bound" quietly wrong.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

from cardpilot.agent.state import Store
from cardpilot.config import resolve_path
from cardpilot.evaluation.schema import GoldenItem, load_golden
from cardpilot.guardrails.pii import redact
from cardpilot.router.base import RouteDecision

_SPACE = re.compile(r"\s+")


class OracleMissError(KeyError):
    """The question is not in the oracle's golden set."""


def normalise_question(text: str) -> str:
    return _SPACE.sub(" ", text).strip()


class OracleRouter:
    name = "oracle"

    def __init__(self, items: Iterable[GoldenItem], *, source: str = "") -> None:
        self.source = source
        by_text: dict[str, dict[tuple[Store, ...], set[str | None]]] = {}
        for item in items:
            stores = tuple(item.gold.stores)
            user = item.meta.get("user_id")
            for text in {normalise_question(item.question), self._redacted(item.question)}:
                by_text.setdefault(text, {}).setdefault(stores, set()).add(
                    str(user) if user is not None else None
                )
        self._by_text = by_text
        if not by_text:
            raise ValueError(f"the oracle's golden set is empty ({source or 'no items'})")

    @staticmethod
    def _redacted(question: str) -> str:
        return normalise_question(redact(question.strip()).text)

    @classmethod
    def from_golden(cls, path: Path | str) -> OracleRouter:
        resolved = resolve_path(Path(path))
        if not resolved.exists():
            raise FileNotFoundError(
                f"oracle golden set {resolved} not found; pass golden=<path to a golden JSONL>"
            )
        return cls(load_golden(resolved), source=str(resolved))

    def __len__(self) -> int:
        return len(self._by_text)

    def gold_stores(self, question: str, *, user_id: str | None = None) -> list[Store]:
        text = normalise_question(question)
        labels = self._by_text.get(text)
        if labels is None:
            raise OracleMissError(
                f"question not in the oracle golden set {self.source or ''}: {text[:120]!r}"
            )
        if len(labels) == 1:
            return list(next(iter(labels)))
        matches = [stores for stores, users in labels.items() if user_id in users]
        if len(matches) != 1:
            raise OracleMissError(
                f"question occurs with different gold stores and user {user_id!r} does not "
                f"pick one: {text[:120]!r}"
            )
        return list(matches[0])

    def route(self, question: str, *, user_id: str | None = None) -> RouteDecision:
        stores = self.gold_stores(question, user_id=user_id)
        if not stores:
            return RouteDecision(out_of_scope=True, rationale="gold: no store holds the answer")
        return RouteDecision(stores=stores, rationale="gold stores from the golden set")


__all__ = ["OracleMissError", "OracleRouter", "normalise_question"]
