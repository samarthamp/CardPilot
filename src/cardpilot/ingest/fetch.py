"""Download every manifest source into data/raw/ and record what was fetched in the lock file."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx

from cardpilot.ingest.manifest import LockEntry, Source

# Several bank sites refuse requests that do not look like a browser.
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/130.0 Safari/537.36"
)
POLITE_DELAY_S = 1.0


@dataclass(frozen=True)
class FetchResult:
    source_id: str
    status: str  # "downloaded" | "cached" | "failed"
    detail: str
    entry: LockEntry | None = None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_format(source: Source, content: bytes, content_type: str) -> None:
    if source.format == "pdf" and not content.startswith(b"%PDF"):
        raise ValueError(f"expected a PDF, got {content_type or 'unknown type'}")
    if source.format == "html" and b"<html" not in content[:4096].lower():
        raise ValueError(f"expected HTML, got {content_type or 'unknown type'}")


def fetch_source(
    source: Source,
    client: httpx.Client,
    *,
    previous: LockEntry | None = None,
    force: bool = False,
) -> FetchResult:
    """Download one source unless an identical copy from the same URL is already on disk."""
    path = source.raw_path
    unchanged = (
        path.exists()
        and previous is not None
        and not force
        and previous.matches(source)  # a corrected URL in the manifest forces a new download
        and sha256_bytes(path.read_bytes()) == previous.sha256
    )
    if unchanged and previous is not None:
        return FetchResult(source.id, "cached", "already on disk, hash matches", previous)
    try:
        response = client.get(source.url)
        response.raise_for_status()
        content = response.content
        content_type = response.headers.get("content-type", "")
        _check_format(source, content, content_type)
    except (httpx.HTTPError, ValueError) as exc:
        return FetchResult(source.id, "failed", f"{type(exc).__name__}: {exc}"[:300])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    entry = LockEntry(
        sha256=sha256_bytes(content),
        bytes=len(content),
        content_type=content_type,
        final_url=str(response.url),
        fetched_at=datetime.now(UTC),
        url=source.url,
    )
    changed = previous is not None and previous.sha256 != entry.sha256
    detail = "content changed since the last fetch" if changed else "ok"
    return FetchResult(source.id, "downloaded", detail, entry)


def fetch_all(
    sources: Iterable[Source],
    lock: dict[str, LockEntry],
    *,
    force: bool = False,
    client: httpx.Client | None = None,
) -> list[FetchResult]:
    """Fetch sources one at a time (politely) and update ``lock`` in place for successes."""
    own_client = client is None
    http = client or httpx.Client(
        headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=90.0
    )
    results = []
    try:
        for index, source in enumerate(sources):
            if index:
                time.sleep(POLITE_DELAY_S if own_client else 0)
            result = fetch_source(source, http, previous=lock.get(source.id), force=force)
            if result.entry is not None:
                lock[source.id] = result.entry
            results.append(result)
    finally:
        if own_client:
            http.close()
    return results
