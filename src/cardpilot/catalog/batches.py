"""H1 work batches (2026-11-28): the facts still undecided, cut into small per-card batches that
reviewers claim one at a time, so two people finish the queue together whatever their speed.

* ``review/batches.json``: the batches, frozen when made (``cardpilot catalog batches``), so a
  batch's items never shift while people work. Each batch holds one card's facts, so a
  reviewer keeps the same documents open.
* ``review/claims.jsonl``: claims and releases, appended one per line. A batch belongs to the
  first reviewer who claimed it until they release it. Claiming happens under a lock (the
  labeling app's sessions are threads of one process), so two people never get one batch.

A batch is done when every one of its facts has a decision, whoever made it.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from cardpilot.catalog.review import REVIEW_DIR
from cardpilot.catalog.schema import ReviewDecision, ReviewItem

BATCHES = REVIEW_DIR / "batches.json"
CLAIMS = REVIEW_DIR / "claims.jsonl"
_LOCK = threading.Lock()

Status = Literal["open", "claimed", "done"]


class Batch(BaseModel):
    batch_id: str
    card_id: str
    item_ids: list[str]


class Claim(BaseModel):
    batch_id: str
    reviewer: str
    action: Literal["claim", "release"] = "claim"
    ts: float


def same_reviewer(a: str, b: str) -> bool:
    return a.strip().casefold() == b.strip().casefold()


def make_batches(
    items: Sequence[ReviewItem],
    decisions: Mapping[str, ReviewDecision],
    *,
    target_size: int = 10,
) -> list[Batch]:
    """The undecided facts, per card in queue order, each card cut into the fewest near-equal
    batches of at most ``target_size``."""
    if target_size < 1:
        raise ValueError("target_size must be at least 1")
    by_card: dict[str, list[str]] = {}
    for item in items:
        if item.item_id not in decisions:
            by_card.setdefault(item.card_id, []).append(item.item_id)
    batches: list[Batch] = []
    for card_id in sorted(by_card):
        ids = by_card[card_id]
        count = math.ceil(len(ids) / target_size)
        size, extra = divmod(len(ids), count)
        start = 0
        for k in range(count):
            end = start + size + (1 if k < extra else 0)
            batches.append(
                Batch(batch_id=f"{card_id}-{k + 1}", card_id=card_id, item_ids=ids[start:end])
            )
            start = end
    return batches


def save_batches(batches: Sequence[Batch], path: Path | None = None) -> None:
    path = BATCHES if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([b.model_dump() for b in batches], indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_batches(path: Path | None = None) -> list[Batch]:
    path = BATCHES if path is None else path
    if not path.exists():
        return []
    return [Batch.model_validate(b) for b in json.loads(path.read_text(encoding="utf-8"))]


def load_claims(path: Path | None = None) -> list[Claim]:
    path = CLAIMS if path is None else path
    if not path.exists():
        return []
    return [
        Claim.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def owners(claims: Iterable[Claim]) -> dict[str, str]:
    """batch id -> its reviewer: the first claim stands until that reviewer releases it."""
    owner: dict[str, str] = {}
    for claim in claims:
        current = owner.get(claim.batch_id)
        if claim.action == "claim" and current is None:
            owner[claim.batch_id] = claim.reviewer
        elif (
            claim.action == "release"
            and current is not None
            and same_reviewer(current, claim.reviewer)
        ):
            del owner[claim.batch_id]
    return owner


def status(
    batch: Batch, owner: Mapping[str, str], decisions: Mapping[str, ReviewDecision]
) -> tuple[Status, int]:
    """(status, number of its facts decided)."""
    decided = sum(1 for item_id in batch.item_ids if item_id in decisions)
    if decided == len(batch.item_ids):
        return "done", decided
    return ("claimed" if batch.batch_id in owner else "open"), decided


def _append(claim: Claim, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(claim.model_dump_json() + "\n")


def claim_next(
    reviewer: str,
    batches: Sequence[Batch],
    decisions: Mapping[str, ReviewDecision],
    *,
    path: Path | None = None,
) -> Batch | None:
    """Give ``reviewer`` the first open batch (None when none is left). Atomic per process."""
    reviewer = reviewer.strip()
    if not reviewer:
        raise ValueError("a reviewer name is required to claim a batch")
    path = CLAIMS if path is None else path
    with _LOCK:
        owner = owners(load_claims(path))
        for batch in batches:
            if status(batch, owner, decisions)[0] == "open":
                _append(Claim(batch_id=batch.batch_id, reviewer=reviewer, ts=time.time()), path)
                return batch
    return None


def release(batch_id: str, reviewer: str, *, path: Path | None = None) -> bool:
    """Give a claimed batch back (only its owner can); True if it was theirs."""
    path = CLAIMS if path is None else path
    with _LOCK:
        current = owners(load_claims(path)).get(batch_id)
        if current is None or not same_reviewer(current, reviewer):
            return False
        claim = Claim(
            batch_id=batch_id, reviewer=reviewer.strip(), action="release", ts=time.time()
        )
        _append(claim, path)
        return True


__all__ = [
    "BATCHES",
    "CLAIMS",
    "Batch",
    "Claim",
    "claim_next",
    "load_batches",
    "load_claims",
    "make_batches",
    "owners",
    "release",
    "same_reviewer",
    "save_batches",
    "status",
]
