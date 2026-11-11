"""The source manifest (what we use and where it comes from) and its lock file (what we fetched).

``data/manifests/sources.yaml`` is edited by hand and committed. ``sources.lock.json`` records the
sha256, size and fetch time of every downloaded file and is committed too, so anyone rebuilding
the dataset can check they got the same bytes. The documents themselves are never committed.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from cardpilot.paths import RAW_DIR, SOURCES_LOCK, SOURCES_MANIFEST

SourceKind = Literal[
    "regulation", "mitc", "fee_schedule", "kfs", "card_terms", "reward_terms", "product_page"
]


class Source(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    title: str
    kind: SourceKind
    publisher: str
    url: str
    format: Literal["html", "pdf"]
    issuer: str | None = None
    cards: list[str] = Field(default_factory=list)  # card ids this document describes
    version_date: date | None = None
    effective_from: date | None = None
    supersedes: list[str] = Field(default_factory=list)
    amends: list[str] = Field(default_factory=list)
    licence_note: str

    @property
    def raw_path(self) -> Path:
        return RAW_DIR / f"{self.id}.{self.format}"


class LockEntry(BaseModel):
    sha256: str
    bytes: int
    content_type: str
    final_url: str
    fetched_at: datetime
    # The URL requested (the manifest's). Entries written before 2026-11-21 lack it.
    url: str | None = None

    def matches(self, source: Source) -> bool:
        """Whether this entry was fetched from the source's current manifest URL."""
        return (self.url or self.final_url) == source.url


def load_manifest(path: Path = SOURCES_MANIFEST) -> list[Source]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    sources = [Source.model_validate(item) for item in raw]
    ids = [s.id for s in sources]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate source ids in {path.name}: {sorted(duplicates)}")
    known = set(ids)
    for source in sources:
        dangling = [ref for ref in (*source.supersedes, *source.amends) if ref not in known]
        if dangling:
            raise ValueError(f"{source.id} refers to unknown sources {dangling}")
    return sources


def load_lock(path: Path = SOURCES_LOCK) -> dict[str, LockEntry]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {key: LockEntry.model_validate(value) for key, value in data.items()}


def save_lock(entries: dict[str, LockEntry], path: Path = SOURCES_LOCK) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {key: entries[key].model_dump(mode="json") for key in sorted(entries)}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
