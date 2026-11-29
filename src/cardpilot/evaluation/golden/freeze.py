"""Freeze golden set v1: the reviewed drafts become ``evals/golden/v1/questions.jsonl``.

``cardpilot golden freeze --dry-run`` reports whether the set can be frozen;
``cardpilot golden freeze`` writes it. The steps:

1. :func:`~cardpilot.evaluation.golden.review.apply_decisions`: every kept draft item with the H2
   decisions applied; it refuses undecided T1/T4 items and stale decisions. Templated items
   (T2, T3, T5, T6) need no human decision: their gold is computed by code and was re-checked
   independently (2026-11-29), so H2 reviewed T1 and T4 only.
2. Refuse T1/T4 items whose remapped evidence went missing (``meta.remap`` status ``missing``).
3. Apply :data:`FREEZE_FIXES` (documented, item by item) when H2 did not already edit the item.
4. Write the canonical file and its sha256, record a ``freeze`` entry in
   ``evals/golden/v1/build_log.json``, and set ``golden_sha256`` in the experiment configs that
   read v1.

All T2/T3/T5 items are kept (decided 2026-11-29: per-type n ≈ 55 for tighter CIs). Critic-rejected
items rescued in the H2 filter audit are reported, not added.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

from cardpilot.config import REPO_ROOT
from cardpilot.evaluation.golden.review import (
    GOLDEN_V1,
    Drafts,
    apply_decisions,
    audit_rescues,
    load_decisions,
)
from cardpilot.evaluation.schema import GoldenItem, save_golden

QUESTIONS: Final = GOLDEN_V1 / "questions.jsonl"
BUILD_LOG: Final = GOLDEN_V1 / "build_log.json"
EXPERIMENT_CONFIGS: Final = (REPO_ROOT / "configs" / "experiments" / "e1.yaml",)


def _free_text(item: GoldenItem) -> GoldenItem:
    gold = item.gold.model_copy(update={"value_type": "text", "value": None})
    meta = {**item.meta, "freeze_fix": "set gold of free-form field names -> judged free text"}
    return item.model_copy(update={"gold": gold, "meta": meta})


# qid -> (applies?, fix, why). Applied only when the item still needs it (H2 may have fixed it).
FREEZE_FIXES: Final[
    dict[str, tuple[Callable[[GoldenItem], bool], Callable[[GoldenItem], GoldenItem], str]]
] = {
    "t1-c795c5fa": (
        lambda i: i.gold.value_type == "set",
        _free_text,
        "Gold was a set of free-form field names ('Name', 'Email ID', 'Telephone number', "
        "'Address'); exact set matching would mark 'phone number' wrong, so the judge scores it "
        "against the reference answer instead.",
    ),
}


class FreezeError(RuntimeError):
    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__(f"{len(problems)} problem(s): " + "; ".join(problems[:8]))


def build_frozen() -> tuple[list[GoldenItem], dict[str, Any]]:
    """The items to freeze and a report; raises FreezeError (or ReviewIncompleteError)."""
    drafts = Drafts.load()
    decisions = load_decisions()
    items = apply_decisions(drafts, decisions)
    problems = [
        f"{i.qid}: remapped evidence missing ({i.meta['remap']})"
        for i in items
        if "missing" in json.dumps(i.meta.get("remap") or {})
    ]
    if problems:
        raise FreezeError(problems)
    fixes: list[dict[str, str]] = []
    out: list[GoldenItem] = []
    for item in items:
        rule = FREEZE_FIXES.get(item.qid)
        if rule is not None and rule[0](item):
            item = rule[1](item)
            fixes.append({"qid": item.qid, "why": rule[2]})
        out.append(item)
    rescued = audit_rescues(drafts, decisions)
    report = {
        "counts": dict(sorted(Counter(i.type for i in out).items())),
        "total": len(out),
        "h2_decisions": len(decisions),
        "fixes": fixes,
        "audit_rescues_not_added": [i.qid for i in rescued],
    }
    return out, report


def _display(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def write_frozen(items: list[GoldenItem], report: dict[str, Any]) -> str:
    sha = save_golden(QUESTIONS, items)
    log = json.loads(BUILD_LOG.read_text()) if BUILD_LOG.exists() else {}
    log["freeze"] = {
        **report,
        "sha256": sha,
        "file": _display(QUESTIONS),
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    BUILD_LOG.write_text(json.dumps(log, indent=1, ensure_ascii=False) + "\n")
    for config in EXPERIMENT_CONFIGS:
        if config.exists():
            text = config.read_text()
            new = re.sub(r"(?m)^golden_sha256:.*$", f"golden_sha256: {sha}", text, count=1)
            config.write_text(new)
    return sha


__all__ = ["FREEZE_FIXES", "QUESTIONS", "FreezeError", "build_frozen", "write_frozen"]
