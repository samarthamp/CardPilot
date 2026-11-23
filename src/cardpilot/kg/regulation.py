"""The regulation subgraph from document structure (no LLM): regulations, clauses, versions.

Clauses come from the structural chunks (``data/processed/chunks/structural.jsonl``), walked
line by line in document order with the chunker's own paragraph and sub-item patterns:

* ``23. ...`` (or a bare ``23.`` line) opens paragraph 23. Paragraph numbers only ever
  increase, so numbered lists inside a paragraph (repeal tables, illustrations) stay in it.
* ``(5) ...`` opens a sub-item. Nesting is tracked by numbering style (numbers, letters, roman
  numerals), so ``(i)`` under ``(6)`` of paragraph 91 is ``91(6)(i)``, while ``(i)`` after
  ``(h)`` is the next letter.
* An "Annex" or "Appendix" heading after the last paragraph ends the clauses (an inline
  "... included in the Annex." does not, because the next line does not start a new sentence).

A clause's ``text`` covers its sub-items too, and ``chunk_ids`` lists every chunk holding any of
that text, so a graph answer cites exactly the chunks the vector store returns.
"""

from __future__ import annotations

import difflib
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from cardpilot.ingest.chunk import Chunk
from cardpilot.ingest.manifest import Source
from cardpilot.kg.schema import DIRECTIONS_2025, SUPERSESSION_SCOPE, clause_key, para_parent
from cardpilot.paths import CHUNKS_DIR

STRUCTURAL_CHUNKS = CHUNKS_DIR / "structural.jsonl"

# "23. text" or a bare "23." line (some paragraphs print their number on a line of its own;
# the chunker's pattern misses those, which is why clauses are re-derived here).
_PARAGRAPH = re.compile(r"^(\d{1,3})\.(?:\s+\S|$)")
_SUBITEM = re.compile(r"^\((\d{1,2}|[a-z]{1,3}|[ivx]{1,5})\)\s")
_STOP = re.compile(r"^(?:annex(?:ure)?|appendix)(?:\s+[ivx\d]+)?\s*$", re.IGNORECASE)
_FOOTNOTE_MARK = re.compile(r"^(?:[ivxl]{1,6}|\d{1,2})$")  # lone amendment/footnote markers
_ROMAN = re.compile(r"^[ivx]+$")
_MAX_PARA_JUMP = 15

# Regulations whose supersession of an older one is limited to some issuers.
REGULATION_SCOPE: dict[str, str] = {DIRECTIONS_2025: SUPERSESSION_SCOPE}


@dataclass
class RegulationRecord:
    id: str
    title: str
    publisher: str
    url: str
    version_date: date | None
    effective_from: date | None
    applies_to: str | None
    supersedes: list[str]
    amends: list[str]

    def row(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "publisher": self.publisher,
            "url": self.url,
            "version_date": self.version_date,
            "effective_from": self.effective_from,
            "applies_to": self.applies_to,
        }


@dataclass
class ClauseRecord:
    key: str
    source_id: str  # the regulation the clause belongs to
    para: str
    text: str  # the clause with its sub-items
    own_text: str  # the clause without its sub-items
    chunk_ids: list[str]
    page: int
    section: str | None
    title: str | None = None
    effective_from: date | None = None
    effective_to: date | None = None
    effective_to_scope: str | None = None
    version_of: str | None = None  # base key, for non-base versions
    text_source_id: str | None = None  # where the text is printed, if not in source_id
    text_scope: str | None = None  # e.g. "amended provisions only" for a partial earlier version
    amendment_note: str | None = None  # what a later amendment changed in this clause

    @property
    def parent_key(self) -> str | None:
        parent = para_parent(self.para)
        return clause_key(self.source_id, parent) if parent else None

    def row(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "source_id": self.source_id,
            "para": self.para,
            "text": self.text,
            "chunk_ids": list(self.chunk_ids),
            "page": self.page,
            "section": self.section,
            "title": self.title,
            "effective_from": self.effective_from,
            "effective_to": self.effective_to,
            "effective_to_scope": self.effective_to_scope,
            "version_of": self.version_of,
            "text_source_id": self.text_source_id or self.source_id,
            "text_scope": self.text_scope,
            "amendment_note": self.amendment_note,
        }


@dataclass
class VersionLink:
    """(old)-[:AMENDED_BY {effective_from, source_id, note}]->(new)."""

    old_key: str
    new_key: str
    effective_from: date
    source_id: str
    note: str
    change: str = "changed"


@dataclass
class RegulationGraph:
    regulations: list[RegulationRecord]
    clauses: dict[str, ClauseRecord]
    versions: list[VersionLink] = field(default_factory=list)

    def clauses_of(self, source_id: str) -> list[ClauseRecord]:
        return [c for c in self.clauses.values() if c.source_id == source_id]


# --- chunks -> clauses ----------------------------------------------------------------------


def load_structural_chunks(path: Path = STRUCTURAL_CHUNKS) -> dict[str, list[Chunk]]:
    by_source: dict[str, list[Chunk]] = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                chunk = Chunk.model_validate(json.loads(line))
                by_source[chunk.source_id].append(chunk)
    for chunks in by_source.values():
        chunks.sort(key=lambda c: c.ordinal)
    return dict(by_source)


def _classify(item: str, stack: Sequence[tuple[str, str]]) -> str:
    if item.isdigit():
        return "num"
    if _ROMAN.match(item):
        letters = [value for kind, value in stack if kind == "alpha"]
        follows_letter = (
            letters
            and len(item) == 1
            and len(letters[-1]) == 1
            and ord(item) == ord(letters[-1]) + 1
        )
        return "alpha" if follows_letter else "roman"
    return "alpha"


def _title(lines: Sequence[str]) -> str | None:
    """A paragraph's heading ("8. Closure of Credit Card"), if its first line is one."""
    body = re.sub(r"^\d{1,3}\.\s*", "", lines[0]).strip() if lines else ""
    if not body and len(lines) > 1:  # bare "22." line, heading on the next line
        body = lines[1].strip()
    if 0 < len(body) <= 90 and not body.endswith((".", ":", ";", ",")):
        return body
    return None


def parse_clauses(source_id: str, chunks: Sequence[Chunk]) -> list[ClauseRecord]:
    """Base-version clauses of one regulation, in document order (dates are set later)."""
    lines = [(chunk, line.strip()) for chunk in chunks for line in chunk.text.split("\n")]
    lines = [(chunk, text) for chunk, text in lines if text]
    order: list[str] = []
    own: dict[str, list[str]] = defaultdict(list)
    chunk_ids: dict[str, list[str]] = defaultdict(list)
    first_chunk: dict[str, Chunk] = {}
    para: str | None = None
    stack: list[tuple[str, str]] = []
    key: str | None = None

    def open_clause(new_key: str, chunk: Chunk) -> str:
        if new_key not in first_chunk:
            order.append(new_key)
            first_chunk[new_key] = chunk
        return new_key

    for index, (chunk, text) in enumerate(lines):
        if para is not None and _STOP.match(text):
            following = lines[index + 1][1] if index + 1 < len(lines) else ""
            if not following or following[0].isupper():
                break
        paragraph = _PARAGRAPH.match(text)
        number = int(paragraph.group(1)) if paragraph else None
        if number is not None and (
            para is None or int(para) < number <= int(para) + _MAX_PARA_JUMP
        ):
            para, stack = str(number), []
            key = open_clause(para, chunk)
        elif para is not None and (sub := _SUBITEM.match(text)):
            item = sub.group(1)
            kind = _classify(item, stack)
            level = next((i for i, (k, _) in enumerate(stack) if k == kind), None)
            if level is not None:
                stack = stack[:level]
            stack.append((kind, item))
            key = open_clause(para + "".join(f"({v})" for _, v in stack), chunk)
        if key is None or _FOOTNOTE_MARK.match(text):
            continue
        own[key].append(text)
        if chunk.chunk_id not in chunk_ids[key]:
            chunk_ids[key].append(chunk.chunk_id)

    clauses = []
    for para_id in order:
        family = [k for k in order if k == para_id or k.startswith(para_id + "(")]
        full = "\n".join(line for k in family for line in own[k])
        ids = list(dict.fromkeys(cid for k in family for cid in chunk_ids[k]))
        if not full.strip():
            continue
        first = first_chunk[para_id]
        clauses.append(
            ClauseRecord(
                key=clause_key(source_id, para_id),
                source_id=source_id,
                para=para_id,
                text=full,
                own_text="\n".join(own[para_id]),
                chunk_ids=ids,
                page=first.page_start,
                section=first.section,
                title=_title(own[para_id]) if "(" not in para_id else None,
            )
        )
    return clauses


# --- manifest -> regulations and dates ---------------------------------------------------------


def regulation_records(sources: Iterable[Source]) -> list[RegulationRecord]:
    return [
        RegulationRecord(
            id=s.id,
            title=s.title,
            publisher=s.publisher,
            url=s.url,
            version_date=s.version_date,
            effective_from=s.effective_from,
            applies_to=REGULATION_SCOPE.get(s.id),
            supersedes=list(s.supersedes),
            amends=list(s.amends),
        )
        for s in sources
        if s.kind == "regulation"
    ]


def apply_dates(clauses: Iterable[ClauseRecord], regulations: Sequence[RegulationRecord]) -> None:
    """effective_from from the regulation; effective_to from whatever supersedes it."""
    by_id = {r.id: r for r in regulations}
    superseded_by: dict[str, RegulationRecord] = {}
    for reg in regulations:
        for old in reg.supersedes:
            superseded_by[old] = reg
    for clause in clauses:
        own = by_id.get(clause.source_id)
        if own is None:
            continue
        if clause.effective_from is None:
            clause.effective_from = own.effective_from
        successor = superseded_by.get(clause.source_id)
        if successor is not None and successor.effective_from and clause.effective_to is None:
            clause.effective_to = successor.effective_from - timedelta(days=1)
            clause.effective_to_scope = successor.applies_to


# --- amendments that substitute a paragraph (deterministic) ------------------------------------

_SUBSTITUTES = re.compile(
    r"(?:modify|substitute|replace)\w*\s+(?:the\s+)?para(?:graph)?\s+"
    r"(?P<para>\d{1,3}(?:\s*\([0-9a-z]{1,5}\))*)",
    re.IGNORECASE,
)
_QUOTED = re.compile(r"[\"“](?P<text>.+)[\"”]", re.DOTALL)
_MONTHS = [
    *("january", "february", "march", "april", "may", "june"),
    *("july", "august", "september", "october", "november", "december"),
]
_IN_FORCE = re.compile(
    r"(?:come into force|come into effect|be effective)\s+(?:from|on)\s+"
    r"(?P<month>[A-Za-z]+)\s+(?P<day>\d{1,2}),?\s+(?P<year>\d{4})",
    re.IGNORECASE,
)


def stated_commencement(clauses: Iterable[ClauseRecord]) -> date | None:
    """The date an amendment says it comes into force ("... from April 01, 2027")."""
    for clause in clauses:
        match = _IN_FORCE.search(clause.own_text.replace("\n", " "))
        if match and match.group("month").lower() in _MONTHS:
            month = _MONTHS.index(match.group("month").lower()) + 1
            return date(int(match.group("year")), month, int(match.group("day")))
    return None


_DASHES = str.maketrans({"–": "-", "—": "-", "‘": "'", "’": "'", "“": '"', "”": '"'})


def _comparable(text: str) -> list[str]:
    text = _SUBITEM.sub("", text.strip(), count=1).translate(_DASHES)
    return text.replace(" - ", " ").split()


def change_note(old: str, new: str, limit: int = 400) -> str:
    """A short word-level description of what changed between two texts."""
    a, b = _comparable(old), _comparable(new)
    parts = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op == "replace":
            parts.append(f"'{' '.join(a[i1:i2])}' -> '{' '.join(b[j1:j2])}'")
        elif op == "delete":
            parts.append(f"deleted '{' '.join(a[i1:i2])}'")
        elif op == "insert":
            parts.append(f"inserted '{' '.join(b[j1:j2])}'")
    note = "; ".join(parts) or "no textual change"
    return note if len(note) <= limit else note[: limit - 3] + "..."


def substitution_versions(
    amendment: RegulationRecord,
    amendment_clauses: Sequence[ClauseRecord],
    base: Mapping[str, ClauseRecord],
) -> tuple[list[ClauseRecord], list[VersionLink]]:
    """New clause versions for paragraphs an amendment substitutes, and their AMENDED_BY links.

    The amendment's text names the paragraph ("shall modify the paragraph 23(5) as below:
    "...""). The new version is in force from the amendment's ``effective_from`` (manifest),
    and the base version ends the day before.
    """
    if amendment.effective_from is None or not amendment.amends:
        return [], []
    target_source = amendment.amends[0]
    starts = amendment.effective_from
    new_clauses, links = [], []
    for clause in amendment_clauses:
        flat = clause.text
        match = _SUBSTITUTES.search(flat.replace("\n", " "))
        quoted = _QUOTED.search(flat)
        if not match or not quoted:
            continue
        para = re.sub(r"\s+", "", match.group("para"))
        old = base.get(clause_key(target_source, para))
        if old is None:
            continue
        new_text = quoted.group("text").strip()
        new = ClauseRecord(
            key=clause_key(target_source, para, starts),
            source_id=target_source,
            para=para,
            text=new_text,
            own_text=new_text,
            chunk_ids=list(clause.chunk_ids),
            page=clause.page,
            section=old.section,
            effective_from=starts,
            version_of=old.key,
            text_source_id=amendment.id,
        )
        old.effective_to = starts - timedelta(days=1)
        new_clauses.append(new)
        links.append(
            VersionLink(old.key, new.key, starts, amendment.id, change_note(old.own_text, new_text))
        )
    return new_clauses, links


def build_regulation_graph(
    sources: Sequence[Source], chunks: Mapping[str, Sequence[Chunk]]
) -> RegulationGraph:
    regulations = regulation_records(sources)
    clauses: dict[str, ClauseRecord] = {}
    for reg in regulations:
        for clause in parse_clauses(reg.id, chunks.get(reg.id, [])):
            clauses[clause.key] = clause
    apply_dates(clauses.values(), regulations)
    graph = RegulationGraph(regulations, clauses)
    for reg in regulations:
        if not reg.amends:
            continue
        stated = stated_commencement(graph.clauses_of(reg.id))
        if stated is not None and reg.effective_from is not None and stated != reg.effective_from:
            raise ValueError(
                f"{reg.id}: the text says it comes into force on {stated}, "
                f"the manifest says {reg.effective_from}"
            )
        new, links = substitution_versions(reg, graph.clauses_of(reg.id), clauses)
        for clause in new:
            clauses[clause.key] = clause
        graph.versions.extend(links)
    return graph


def earlier_version(
    current: ClauseRecord,
    text: str,
    *,
    starts: date,
    amended_on: date,
    text_source_id: str,
    chunk_ids: Sequence[str],
) -> ClauseRecord:
    """The version of ``current`` that applied before an amendment of ``amended_on``."""
    return replace(
        current,
        key=clause_key(current.source_id, current.para, starts),
        text=text,
        own_text=text,
        chunk_ids=list(chunk_ids),
        title=None,
        effective_from=starts,
        effective_to=amended_on - timedelta(days=1),
        effective_to_scope=None,
        version_of=current.key,
        text_source_id=text_source_id,
    )
