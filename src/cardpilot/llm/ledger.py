"""Append-only JSONL ledger of every LLM request (cache hits included), for budgeting."""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LedgerEntry:
    """One request. Token counts and notional cost describe the response, even on a cache hit,
    so summaries can separate what was actually spent (live calls) from what the cache saved."""

    run_id: str
    role: str | None
    model: str
    effort: str | None
    cache_hit: bool
    key: str
    cli_version: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    models_seen: list[str] = field(default_factory=list)
    notional_cost_usd: float = 0.0
    cli_duration_ms: int = 0
    wall_ms: int = 0
    num_turns: int = 0
    error: str | None = None
    ts: float = field(default_factory=time.time)


class UsageLedger:
    """One JSONL file per run under ``directory``. Safe to share between threads."""

    def __init__(self, directory: Path, run_id: str | None = None) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        self.path = directory / f"{self.run_id}.jsonl"
        self._lock = threading.Lock()

    def record(self, entry: LedgerEntry) -> None:
        line = json.dumps(asdict(entry), ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def read_entries(paths: Iterable[Path]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            entries.extend(json.loads(line) for line in handle if line.strip())
    return entries


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile (q in [0, 1]); 0.0 for an empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def summarize(entries: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per-model totals. Tokens, cost and latency cover successful live calls only."""
    by_model: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        by_model.setdefault(entry["model"], []).append(entry)
    rows = []
    for model, items in sorted(by_model.items()):
        live = [e for e in items if not e["cache_hit"] and not e.get("error")]
        wall = [float(e["wall_ms"]) for e in live]
        rows.append(
            {
                "model": model,
                "requests": len(items),
                "cache_hits": sum(bool(e["cache_hit"]) for e in items),
                "errors": sum(bool(e.get("error")) for e in items),
                "input_tokens": sum(e["input_tokens"] for e in live),
                "cache_read_tokens": sum(e["cache_read_tokens"] for e in live),
                "cache_creation_tokens": sum(e["cache_creation_tokens"] for e in live),
                "output_tokens": sum(e["output_tokens"] for e in live),
                "notional_cost_usd": round(sum(e["notional_cost_usd"] for e in live), 4),
                "p50_wall_ms": percentile(wall, 0.5),
                "p95_wall_ms": percentile(wall, 0.95),
            }
        )
    return rows
