"""Two chunking strategies, compared in experiment E0.

* ``structural``: follows the document's own numbering. A chunk starts at a numbered paragraph
  ("23. ...") or a heading ("Chapter II", "D. Billing"), keeps sub-items such as "(5)" with
  their parent, and records which paragraph ids it covers (e.g. ``23``, ``23(5)``). Those ids
  let graph clauses and golden-set evidence point at exact chunks.
* ``fixed``: fixed-size character windows with overlap, ignoring structure. The usual baseline.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel

from cardpilot.ingest.parse import ParsedDocument

Strategy = Literal["structural", "fixed"]

# Roughly 400-500 tokens of regulatory prose per structural chunk.
STRUCTURAL_MAX_CHARS = 1800
STRUCTURAL_MIN_CHARS = 400
FIXED_WINDOW_CHARS = 1600
FIXED_OVERLAP_CHARS = 200

MIN_CHUNK_ALNUM = 20

_PARAGRAPH = re.compile(r"^(\d{1,3})\.\s+\S")
_SUBITEM = re.compile(r"^\((\d{1,2}|[a-z]{1,3}|[ivx]{1,5})\)\s")
_CHAPTER = re.compile(r"^(?:chapter|part)\s+[ivxlc\d]+\b", re.IGNORECASE)
_LETTER_SECTION = re.compile(r"^[A-Z]\.\s+[A-Z]")


class Chunk(BaseModel):
    chunk_id: str
    source_id: str
    strategy: Strategy
    ordinal: int
    text: str
    page_start: int
    page_end: int
    section: str | None = None
    para_ids: list[str] = []


@dataclass
class _Line:
    text: str
    page: int


@dataclass
class _Unit:
    section: str | None
    lines: list[_Line] = field(default_factory=list)
    para_ids: list[str] = field(default_factory=list)

    @property
    def size(self) -> int:
        return sum(len(line.text) + 1 for line in self.lines)


def _lines(document: ParsedDocument) -> Iterator[_Line]:
    for page in document.pages:
        for text in page.text.split("\n"):
            if text.strip():
                yield _Line(text.strip(), page.number)


def _units(document: ParsedDocument) -> list[_Unit]:
    """Split the document into paragraph-level units, tracking the heading path."""
    chapter: str | None = None
    letter: str | None = None
    current_para: str | None = None
    units: list[_Unit] = []
    unit: _Unit | None = None

    def section() -> str | None:
        parts = [p for p in (chapter, letter) if p]
        return " / ".join(parts) or None

    for line in _lines(document):
        is_chapter = bool(_CHAPTER.match(line.text)) and len(line.text) < 120
        is_letter = bool(_LETTER_SECTION.match(line.text)) and len(line.text) < 120
        paragraph = _PARAGRAPH.match(line.text)
        if is_chapter or is_letter:
            if is_chapter:
                chapter, letter = line.text, None
            else:
                letter = line.text
            unit = None  # a heading closes the running unit; it is carried as metadata
            continue
        if paragraph or unit is None:
            unit = _Unit(section=section())
            units.append(unit)
            if paragraph:
                current_para = paragraph.group(1)
                unit.para_ids.append(current_para)
        subitem = _SUBITEM.match(line.text)
        if subitem and current_para is not None:
            unit.para_ids.append(f"{current_para}({subitem.group(1)})")
        unit.lines.append(line)
    return units


def _alnum(unit: _Unit) -> int:
    return sum(ch.isalnum() for line in unit.lines for ch in line.text)


def _split_long(unit: _Unit, max_chars: int) -> list[_Unit]:
    """Split an oversized unit at sub-item boundaries (or anywhere, as a last resort)."""
    if unit.size <= max_chars:
        return [unit]
    pieces: list[_Unit] = []
    piece = _Unit(section=unit.section)
    parent = unit.para_ids[0] if unit.para_ids else None
    for line in unit.lines:
        starts_item = bool(_SUBITEM.match(line.text))
        if (
            piece.lines
            and (piece.size + len(line.text) > max_chars)
            and (starts_item or piece.size > max_chars)
        ):
            pieces.append(piece)
            piece = _Unit(section=unit.section)
        if not piece.lines and parent is not None:
            piece.para_ids.append(parent)
        subitem = _SUBITEM.match(line.text)
        if subitem and parent is not None:
            piece.para_ids.append(f"{parent}({subitem.group(1)})")
        piece.lines.append(line)
    pieces.append(piece)
    return pieces


def _merge_small(units: Sequence[_Unit], min_chars: int, max_chars: int) -> list[_Unit]:
    merged: list[_Unit] = []
    for unit in units:
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and previous.section == unit.section
            and previous.size < min_chars
            and previous.size + unit.size <= max_chars
        ):
            previous.lines.extend(unit.lines)
            previous.para_ids.extend(unit.para_ids)
        else:
            merged.append(_Unit(unit.section, list(unit.lines), list(unit.para_ids)))
    return merged


def structural_chunks(
    document: ParsedDocument,
    *,
    max_chars: int = STRUCTURAL_MAX_CHARS,
    min_chars: int = STRUCTURAL_MIN_CHARS,
) -> list[Chunk]:
    units = [piece for unit in _units(document) for piece in _split_long(unit, max_chars)]
    # Drop fragments with almost no text (stray page numbers, lone bullets).
    kept = [u for u in _merge_small(units, min_chars, max_chars) if _alnum(u) >= MIN_CHUNK_ALNUM]
    chunks = []
    for ordinal, unit in enumerate(kept):
        chunks.append(
            Chunk(
                chunk_id=f"{document.source_id}:structural:{ordinal:04d}",
                source_id=document.source_id,
                strategy="structural",
                ordinal=ordinal,
                text="\n".join(line.text for line in unit.lines),
                page_start=unit.lines[0].page,
                page_end=unit.lines[-1].page,
                section=unit.section,
                para_ids=list(dict.fromkeys(unit.para_ids)),
            )
        )
    return chunks


def fixed_chunks(
    document: ParsedDocument,
    *,
    window: int = FIXED_WINDOW_CHARS,
    overlap: int = FIXED_OVERLAP_CHARS,
) -> list[Chunk]:
    """Sliding character windows that end on whitespace, with page numbers tracked by offset."""
    if not 0 <= overlap < window:
        raise ValueError("overlap must be non-negative and smaller than the window")
    text_parts: list[str] = []
    page_at: list[tuple[int, int]] = []
    for page in document.pages:
        start = sum(len(part) for part in text_parts)
        text_parts.append(page.text + "\n")
        page_at.append((start, page.number))
    text = "".join(text_parts)

    def page_of(offset: int) -> int:
        return max((number for start, number in page_at if start <= offset), default=1)

    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + window)
        if end < len(text):
            cut = text.rfind(" ", start + window // 2, end)
            end = cut if cut > start else end
        body = text[start:end].strip()
        if body:
            ordinal = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{document.source_id}:fixed:{ordinal:04d}",
                    source_id=document.source_id,
                    strategy="fixed",
                    ordinal=ordinal,
                    text=body,
                    page_start=page_of(start),
                    page_end=page_of(max(start, end - 1)),
                )
            )
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_document(document: ParsedDocument, strategy: Strategy) -> list[Chunk]:
    return structural_chunks(document) if strategy == "structural" else fixed_chunks(document)
