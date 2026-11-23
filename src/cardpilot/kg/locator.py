"""Text locators: point at a passage of a fetched source instead of storing it verbatim.

Third-party documents (RBI directions, bank terms) are fetched by script and never committed.
Extracted data that needs a long passage (the 2024 amendment's pre-amendment provisions, up to
~950 characters each) stores a locator instead, which is safe to commit:

    {"source_id": "...", "sha256": "<hex of the exact text, UTF-8>",
     "prefix": "<first <=60 chars>", "suffix": "<last <=60 chars>"}

At build time :func:`resolve` searches the parsed source (``data/interim/parsed/<source_id>.json``)
between the anchors, with whitespace runs collapsed on both sides, and returns the passage whose
hash matches: either the source's own span or that span with its whitespace collapsed (the
extractor sometimes flattens line breaks). Anything else raises :class:`LocatorError`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from cardpilot.ingest.parse import ParsedDocument
from cardpilot.paths import PARSED_DIR

ANCHOR_CHARS = 60


class LocatorError(LookupError):
    """A locator could not be made or resolved against its source."""


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _collapse(text: str) -> str:
    return " ".join(text.split())


def _normalise(text: str) -> tuple[str, list[int]]:
    """``text`` with every whitespace run as one space, and each output char's index in ``text``."""
    out: list[str] = []
    index: list[int] = []
    in_space = False
    for i, ch in enumerate(text):
        if ch.isspace():
            if in_space:
                continue
            out.append(" ")
            in_space = True
        else:
            out.append(ch)
            in_space = False
        index.append(i)
    return "".join(out), index


def _occurrences(haystack: str, needle: str, start: int = 0) -> Iterator[int]:
    pos = haystack.find(needle, start)
    while pos >= 0:
        yield pos
        pos = haystack.find(needle, pos + 1)


def _anchor(text: str) -> str:
    """An anchor as searched: whitespace runs collapsed, stripped (anchors are cut mid-text)."""
    return _collapse(text)


def resolve(locator: dict[str, Any], source_text: str) -> str:
    """The exact passage ``locator`` points at in ``source_text``; raises LocatorError."""
    digest = str(locator.get("sha256", ""))
    prefix = _anchor(str(locator.get("prefix", "")))
    suffix = _anchor(str(locator.get("suffix", "")))
    if not (digest and prefix and suffix):
        raise LocatorError(f"incomplete locator {locator!r}")
    norm, index = _normalise(source_text)
    for start in _occurrences(norm, prefix):
        for end in _occurrences(norm, suffix, start):
            stop = end + len(suffix)
            span = source_text[index[start] : index[stop - 1] + 1]
            for candidate in (span, _collapse(span)):
                if sha256(candidate) == digest:
                    return candidate
    raise LocatorError(
        f"passage {prefix[:30]!r}...{suffix[-30:]!r} (sha256 {digest[:12]}) not found in "
        f"source {locator.get('source_id')!r}; re-fetch and re-parse it, or re-run the extraction"
    )


def make(text: str, source_id: str, source_text: str) -> dict[str, str]:
    """A locator for ``text`` (exact), verified to resolve back to it in ``source_text``."""
    if not text.strip():
        raise LocatorError("cannot locate an empty passage")
    locator = {
        "source_id": source_id,
        "sha256": sha256(text),
        "prefix": text[:ANCHOR_CHARS],
        "suffix": text[-ANCHOR_CHARS:],
    }
    if resolve(locator, source_text) != text:  # pragma: no cover - resolve checks the hash
        raise LocatorError("locator round trip failed")
    return locator


def parsed_text(source_id: str, parsed_dir: Path = PARSED_DIR) -> str:
    """The full text of a parsed source; raises LocatorError if it has not been parsed."""
    path = parsed_dir / f"{source_id}.json"
    if not path.exists():
        raise LocatorError(
            f"{path} is missing: run `cardpilot data fetch` and `cardpilot data parse` "
            f"for {source_id}"
        )
    return ParsedDocument.model_validate_json(path.read_text(encoding="utf-8")).text


class SourceTexts:
    """Lazily loaded source texts by id (a cache over :func:`parsed_text` or any loader)."""

    def __init__(self, loader: Callable[[str], str] = parsed_text) -> None:
        self._loader = loader
        self._texts: dict[str, str] = {}

    def __call__(self, source_id: str) -> str:
        if source_id not in self._texts:
            self._texts[source_id] = self._loader(source_id)
        return self._texts[source_id]

    @classmethod
    def of(cls, texts: dict[str, str]) -> SourceTexts:
        """Fixed texts (tests); an unknown id raises LocatorError."""

        def load(source_id: str) -> str:
            if source_id not in texts:
                raise LocatorError(f"no text for source {source_id!r}")
            return texts[source_id]

        return cls(load)
