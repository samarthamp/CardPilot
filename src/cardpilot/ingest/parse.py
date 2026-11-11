"""Turn raw PDFs and HTML pages into clean, page-numbered text.

PDFs go through pdfplumber (MIT licence; PyMuPDF would bring AGPL into an MIT repo). Tables are
kept separately so the catalog extractor can see fee slabs as rows, while the chunkers index only
the running text. HTML pages are reduced to their main content block.
"""

from __future__ import annotations

import re
from itertools import pairwise
from pathlib import Path
from typing import Any

import pdfplumber
from bs4 import BeautifulSoup, Tag
from pydantic import BaseModel, Field

from cardpilot.ingest.manifest import Source

_SPACES = re.compile(r"[ \t   ]+")
# A list marker "(5)" or a paragraph number "36." alone on its line: the HTML/PDF layout put the
# text on the next line. Merged back so the chunker sees "36. Text" (fixed 2026-11-22: lone
# paragraph numbers hid 2025 Directions ¶8, 36, 45, 50, 58, 67, 68 from the structural chunker).
_LONE_MARKER = re.compile(r"^(?:\((?:\d{1,2}|[a-z]{1,3}|[ivx]{1,5})\)|\d{1,3}\.)$")
_MIN_GUTTER_PT = 8
_MIN_WORDS_FOR_COLUMNS = 80


class Page(BaseModel):
    number: int
    text: str
    tables: list[list[list[str]]] = Field(default_factory=list)


class ParsedDocument(BaseModel):
    source_id: str
    format: str
    title: str
    pages: list[Page]

    @property
    def text(self) -> str:
        return "\n".join(page.text for page in self.pages)


def normalize_lines(text: str) -> str:
    """Collapse whitespace, drop empty lines, and re-attach list markers such as "(5)" and
    paragraph numbers such as "36." that HTML layouts put on a line of their own."""
    lines = [_SPACES.sub(" ", line).strip() for line in text.replace("\r", "\n").split("\n")]
    lines = [line for line in lines if line]
    merged: list[str] = []
    for line in lines:
        if merged and _LONE_MARKER.match(merged[-1]):
            merged[-1] = f"{merged[-1]} {line}"
        else:
            merged.append(line)
    return "\n".join(merged)


def column_bounds(words: list[dict[str, Any]], left: float, right: float) -> list[float]:
    """x-positions that split a page into text columns, or ``[]`` for a single column.

    A gutter is a vertical strip at least ``_MIN_GUTTER_PT`` wide, in the middle 70% of the page,
    that (almost) no word crosses. A few crossings are tolerated so full-width headings don't
    hide the gutter.
    """
    if len(words) < _MIN_WORDS_FOR_COLUMNS:
        return []
    width = int(right - left) + 1
    crossings = [0] * width
    for word in words:
        for x in range(max(0, int(word["x0"] - left)), min(width, int(word["x1"] - left) + 1)):
            crossings[x] += 1
    allowed = max(1, int(0.02 * len(words)))
    lo, hi = int(0.15 * width), int(0.85 * width)
    bounds, run_start = [], None
    for x in range(lo, hi + 1):
        empty = x < hi and crossings[x] <= allowed
        if empty and run_start is None:
            run_start = x
        elif not empty and run_start is not None:
            if x - run_start >= _MIN_GUTTER_PT:
                bounds.append(left + (run_start + x) / 2)
            run_start = None
    return bounds


def _page_text(page: Any, tables: list[Any]) -> str:
    """Text in reading order: column by column for multi-column pages without big tables."""
    table_area = sum((t.bbox[2] - t.bbox[0]) * (t.bbox[3] - t.bbox[1]) for t in tables)
    page_area = page.width * page.height
    bounds = []
    if table_area < 0.4 * page_area:
        words = page.extract_words(x_tolerance=1.5, y_tolerance=3)
        bounds = column_bounds(words, page.bbox[0], page.bbox[2])
    if not bounds:
        return str(page.extract_text(x_tolerance=1.5, y_tolerance=3) or "")
    edges = [page.bbox[0], *bounds, page.bbox[2]]
    columns = [
        page.crop((x0, page.bbox[1], x1, page.bbox[3])).extract_text(x_tolerance=1.5, y_tolerance=3)
        for x0, x1 in pairwise(edges)
    ]
    return "\n".join(c for c in columns if c)


Bbox = tuple[float, float, float, float]


def fill_merged_cells(cells: list[Bbox], data: list[list[str | None]]) -> list[list[str]]:
    """Repeat each merged cell's text at every grid position it covers.

    pdfplumber lays a table on a grid whose columns are the cells' distinct left edges and whose
    rows are their distinct top edges. A position no cell starts at comes back as ``None``: it
    is covered by a cell spanning several rows or columns, such as one fee printed once for a
    group of cards. A genuinely empty cell comes back as ``""``. Leaving ``None`` blank (as this
    parser did until 2026-11-21) erased fees that the PDF clearly shows for those cards.
    """
    xs = sorted({cell[0] for cell in cells})
    tops = sorted({cell[1] for cell in cells})

    def text_of(cell: Bbox) -> str:
        i, j = tops.index(cell[1]), xs.index(cell[0])
        return (data[i][j] or "") if i < len(data) and j < len(data[i]) else ""

    filled: list[list[str]] = []
    for i, row in enumerate(data):
        out: list[str] = []
        for j, value in enumerate(row):
            if value is None and i < len(tops) and j < len(xs):
                x, top = xs[j], tops[i]
                covering = [c for c in cells if c[0] <= x < c[2] and c[1] <= top < c[3]]
                if covering:
                    value = text_of(min(covering, key=lambda c: (c[2] - c[0]) * (c[3] - c[1])))
            out.append((value or "").strip())
        filled.append(out)
    return filled


def parse_pdf(path: Path) -> list[Page]:
    pages = []
    with pdfplumber.open(path) as pdf:
        for number, raw_page in enumerate(pdf.pages, start=1):
            # Some PDFs carry a whole artboard on every page; keep only what is visible.
            page = raw_page.within_bbox(raw_page.bbox)
            found = page.find_tables()  # once per page: it is the expensive step
            tables = []
            for table in found:
                data = table.extract()
                if data and len(data) > 1:
                    tables.append(fill_merged_cells(list(table.cells), data))
            text = normalize_lines(_page_text(page, found))
            pages.append(Page(number=number, text=text, tables=tables))
            raw_page.close()  # drop pdfplumber's per-page layout cache; long PDFs exhaust RAM
    return pages


def _main_content(soup: BeautifulSoup) -> Tag:
    # RBI pages keep the document in table.tablebg; elsewhere take <main>/<article>, or the
    # element holding the most text once navigation chrome is removed.
    for selector in ("table.tablebg", "main", "article"):
        found = soup.select_one(selector)
        if isinstance(found, Tag) and len(found.get_text(strip=True)) > 500:
            return found
    for tag in soup(["nav", "header", "footer", "aside", "form"]):
        tag.decompose()
    body = soup.body or soup
    candidates = [el for el in body.find_all("div") if isinstance(el, Tag)]
    best = max(candidates, key=lambda el: len(el.get_text(strip=True)), default=body)
    return best if isinstance(best, Tag) else soup


def parse_html(path: Path) -> tuple[str, list[Page]]:
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "lxml")
    title = soup.title.get_text(strip=True) if soup.title else ""
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    content = _main_content(soup)
    return title, [Page(number=1, text=normalize_lines(content.get_text("\n")))]


def parse_source(source: Source) -> ParsedDocument:
    path = source.raw_path
    if not path.exists():
        raise FileNotFoundError(f"{source.id}: not fetched yet ({path})")
    if source.format == "pdf":
        pages = parse_pdf(path)
    else:
        _, pages = parse_html(path)
    return ParsedDocument(
        source_id=source.id, format=source.format, title=source.title, pages=pages
    )
