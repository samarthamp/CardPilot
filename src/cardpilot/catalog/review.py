"""The H1 review queue and the reviewer's decisions, both plain JSONL files committed to the repo.

* ``review/queue.jsonl``: every extracted fact, flagged items first (rewritten by each extraction).
* ``review/catalog_review.jsonl``: the reviewers' decisions, appended one per line. The latest
  decision for an item wins, so a reviewer can change their mind. Each records who decided
  (``reviewer``), since H1 can be split between people using one labeling app; the app's
  sessions are threads of one process, so appends are serialised by a lock.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from cardpilot.catalog.schema import Decision, ReviewDecision, ReviewItem
from cardpilot.paths import CATALOG_DIR

REVIEW_DIR = CATALOG_DIR / "review"
QUEUE = REVIEW_DIR / "queue.jsonl"
DECISIONS = REVIEW_DIR / "catalog_review.jsonl"
_APPEND_LOCK = threading.Lock()  # one labeling app, several reviewers' sessions


def save_queue(items: list[ReviewItem], path: Path = QUEUE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(items, key=lambda item: (not item.flags, item.card_id, item.item_id))
    with path.open("w", encoding="utf-8") as handle:
        for item in ordered:
            handle.write(item.model_dump_json() + "\n")


def load_queue(path: Path | None = None) -> list[ReviewItem]:
    path = QUEUE if path is None else path
    if not path.exists():
        return []
    return [ReviewItem.model_validate_json(line) for line in path.read_text().splitlines() if line]


def load_decisions(path: Path | None = None) -> dict[str, ReviewDecision]:
    """Latest decision per item id."""
    path = DECISIONS if path is None else path
    decisions: dict[str, ReviewDecision] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                decision = ReviewDecision.model_validate_json(line)
                decisions[decision.item_id] = decision
    return decisions


def record_decision(
    item_id: str,
    decision: Decision,
    *,
    value: Any = None,
    unit: str | None = None,
    conditions: str | None = None,
    note: str = "",
    reviewer: str = "",
    path: Path | None = None,
) -> ReviewDecision:
    path = DECISIONS if path is None else path
    entry = ReviewDecision(
        item_id=item_id,
        decision=decision,
        value=value,
        unit=unit,
        conditions=conditions,
        note=note,
        ts=time.time(),
        reviewer=reviewer.strip(),
    )
    line = json.dumps(entry.model_dump(), ensure_ascii=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with _APPEND_LOCK, path.open("a", encoding="utf-8") as handle:
        handle.write(line)
    return entry


def progress(items: list[ReviewItem], decisions: dict[str, ReviewDecision]) -> dict[str, int]:
    counts = {
        "total": len(items),
        "decided": 0,
        "accept": 0,
        "edit": 0,
        "reject": 0,
        "ambiguous": 0,
    }
    for item in items:
        decision = decisions.get(item.item_id)
        if decision is not None:
            counts["decided"] += 1
            counts[decision.decision] += 1
    return counts
