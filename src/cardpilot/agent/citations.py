"""Citation post-processing shared by every arm: keep only evidence ids the arm retrieved.

The model is asked to copy source ids verbatim, but it does not always: a live check
(2026-11-22) returned ``hdfc-mitc:structural:0042`` for ``chunk:hdfc-mitc:structural:0042``.
:func:`resolve_citations` applies the ``Pipeline`` contract rule (``answer.citations`` contains
only retrieved ids) deterministically:

1. A citation that is a retrieved id is kept.
2. Otherwise, after trimming whitespace and wrapping quotes or brackets, a citation that is a
   retrieved id, or that **exactly one** retrieved id ends with (at a ``:`` boundary, so ``42``
   never matches ``…:0042``), is mapped to that id.
3. Anything else is dropped, with the reason (``unknown``, ``ambiguous`` or ``empty``).

Kept ids are de-duplicated and keep the model's order. The result says what was mapped and
dropped, for the trace.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

DropReason = Literal["unknown", "ambiguous", "empty"]

_WRAPPERS = "\"'`[]()<>{} \t\r\n"


@dataclass(frozen=True)
class CitationFix:
    """The outcome of resolving one answer's citations against the retrieved evidence ids."""

    citations: list[str]  # final citations: retrieved ids only, de-duplicated, in model order
    mapped: dict[str, str] = field(default_factory=dict)  # model's string -> retrieved id
    dropped: list[tuple[str, DropReason]] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.mapped or self.dropped)

    def trace_event(self) -> dict[str, Any]:
        return {
            "step": "citations",
            "kept": list(self.citations),
            "mapped": dict(self.mapped),
            "dropped": [{"citation": text, "reason": reason} for text, reason in self.dropped],
        }


def _normalise(text: str) -> str:
    return text.strip(_WRAPPERS)


def _suffix_matches(candidate: str, retrieved: Sequence[str]) -> list[str]:
    """Retrieved ids that end with ``candidate`` right after a ``:``."""
    tail = ":" + candidate
    return [rid for rid in retrieved if rid.endswith(tail)]


def resolve_citations(citations: Iterable[str], retrieved: Iterable[str]) -> CitationFix:
    """Keep, map back or drop each citation so that only retrieved ids remain."""
    known = list(dict.fromkeys(retrieved))
    known_set = set(known)
    kept: dict[str, None] = {}
    mapped: dict[str, str] = {}
    dropped: list[tuple[str, DropReason]] = []
    for raw in citations:
        text = str(raw)
        if text in known_set:
            kept[text] = None
            continue
        candidate = _normalise(text)
        if not candidate:
            dropped.append((text, "empty"))
            continue
        if candidate in known_set:
            mapped[text] = candidate
            kept[candidate] = None
            continue
        matches = _suffix_matches(candidate, known)
        if len(matches) == 1:
            mapped[text] = matches[0]
            kept[matches[0]] = None
        elif matches:
            dropped.append((text, "ambiguous"))
        else:
            dropped.append((text, "unknown"))
    return CitationFix(citations=list(kept), mapped=mapped, dropped=dropped)


__all__ = ["CitationFix", "DropReason", "resolve_citations"]
