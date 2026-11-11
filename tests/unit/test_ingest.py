from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from cardpilot.ingest.chunk import fixed_chunks, structural_chunks
from cardpilot.ingest.fetch import fetch_source, sha256_bytes
from cardpilot.ingest.manifest import LockEntry, Source, load_lock, load_manifest, save_lock
from cardpilot.ingest.parse import (
    Page,
    ParsedDocument,
    column_bounds,
    fill_merged_cells,
    normalize_lines,
)

RBI_LIKE = """Chapter I – Preliminary
A. Short Title and Commencement
1. These Directions shall be called the Example Directions, 2025.
2. These Directions shall come into force with immediate effect.
Chapter II – Conduct of Credit Card Business
D. Billing
23. Card-issuers shall follow these billing rules:
(1) There shall be no delay in sending statements.
(5) Late payment charges shall be levied only on the outstanding amount after the due date.
24. Interest shall not be charged on fees.
"""


def _doc(text: str, source_id: str = "doc") -> ParsedDocument:
    return ParsedDocument(
        source_id=source_id, format="html", title="t", pages=[Page(number=1, text=text)]
    )


def test_normalize_reattaches_lone_list_markers() -> None:
    assert normalize_lines("(5)\n  Late fees   apply.\n\n") == "(5) Late fees apply."


def test_structural_chunks_track_sections_and_paragraph_ids() -> None:
    chunks = structural_chunks(_doc(RBI_LIKE), min_chars=0)

    by_para = {pid: c for c in chunks for pid in c.para_ids}
    assert by_para["23(5)"].section == "Chapter II – Conduct of Credit Card Business / D. Billing"
    assert "outstanding amount after the due date" in by_para["23(5)"].text
    assert by_para["1"].section.startswith("Chapter I")
    assert all(c.chunk_id == f"doc:structural:{c.ordinal:04d}" for c in chunks)


def test_small_paragraphs_merge_within_a_section_only() -> None:
    chunks = structural_chunks(_doc(RBI_LIKE), min_chars=400, max_chars=2000)
    sections = [c.section for c in chunks]
    assert len(sections) == len(set(sections))  # one merged chunk per section here
    assert next(c for c in chunks if "23" in c.para_ids).para_ids[-1] == "24"


def test_oversized_paragraph_splits_at_sub_items_and_keeps_its_parent_id() -> None:
    items = "\n".join(f"({i}) " + "word " * 60 for i in range(1, 9))
    chunks = structural_chunks(_doc(f"7. Long paragraph:\n{items}"), max_chars=700, min_chars=0)
    assert len(chunks) > 1
    assert all(c.para_ids[0] == "7" for c in chunks)
    assert all(len(c.text) <= 700 for c in chunks)


def test_fixed_chunks_overlap_and_cover_the_text() -> None:
    text = " ".join(f"token{i}" for i in range(2000))
    chunks = fixed_chunks(_doc(text), window=500, overlap=100)
    assert len(chunks) > 10
    assert chunks[0].text.split()[0] == "token0"
    assert chunks[-1].text.split()[-1] == "token1999"
    tail = chunks[0].text[-60:].split()[-1]
    assert tail in chunks[1].text  # overlapping windows share text


def test_column_bounds_finds_a_gutter_but_not_inside_one_column() -> None:
    def word(x0: float, x1: float) -> dict[str, float]:
        return {"x0": x0, "x1": x1}

    two_columns = [word(10, 90) for _ in range(60)] + [word(110, 190) for _ in range(60)]
    (bound,) = column_bounds(two_columns, 0, 200)
    assert 90 < bound < 110
    assert column_bounds([word(10, 190) for _ in range(120)], 0, 200) == []


def _source(tmp_path: Path) -> Source:
    return Source(
        id="example",
        title="Example",
        kind="mitc",
        publisher="Bank",
        url="https://bank.example/doc.pdf",
        format="pdf",
        licence_note="test",
    )


def test_fetch_downloads_then_serves_the_cached_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("cardpilot.ingest.manifest.RAW_DIR", tmp_path)
    body = b"%PDF-1.7 fake"
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, content=body, headers={"content-type": "application/pdf"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = _source(tmp_path)

    first = fetch_source(source, client)
    second = fetch_source(source, client, previous=first.entry)

    assert first.status == "downloaded"
    assert first.entry is not None
    assert first.entry.sha256 == sha256_bytes(body)
    assert second.status == "cached"
    assert len(calls) == 1


def test_fetch_downloads_again_when_the_manifest_url_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: a corrected URL used to be ignored because only the file hash was compared.
    monkeypatch.setattr("cardpilot.ingest.manifest.RAW_DIR", tmp_path)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, content=b"%PDF-1.7 fake", headers={"content-type": "x"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = _source(tmp_path)
    first = fetch_source(source, client)
    assert first.entry is not None
    assert first.entry.url == source.url

    moved = source.model_copy(update={"url": "https://bank.example/v2/doc.pdf"})
    second = fetch_source(moved, client, previous=first.entry)

    assert second.status == "downloaded"
    assert calls == [source.url, moved.url]


def test_lock_entries_without_a_url_fall_back_to_the_final_url(tmp_path: Path) -> None:
    source = _source(tmp_path)
    entry = LockEntry(
        sha256="0" * 64,
        bytes=1,
        content_type="application/pdf",
        final_url=source.url,
        fetched_at=datetime(2026, 11, 8, tzinfo=UTC),
    )
    assert entry.matches(source)
    assert not entry.matches(source.model_copy(update={"url": "https://elsewhere.example/x.pdf"}))


def test_fetch_rejects_html_served_in_place_of_a_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("cardpilot.ingest.manifest.RAW_DIR", tmp_path)
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, content=b"<html>blocked</html>")
        )
    )
    assert fetch_source(_source(tmp_path), client).status == "failed"


def test_lock_round_trip(tmp_path: Path) -> None:
    entry = LockEntry(
        sha256="ab",
        bytes=2,
        content_type="application/pdf",
        final_url="u",
        fetched_at=datetime.now(UTC),
    )
    save_lock({"x": entry}, tmp_path / "lock.json")
    assert load_lock(tmp_path / "lock.json") == {"x": entry}


def test_manifest_rejects_dangling_references(tmp_path: Path) -> None:
    manifest = tmp_path / "sources.yaml"
    manifest.write_text(
        "- {id: a, title: A, kind: regulation, publisher: P, url: u, format: html,"
        " licence_note: n, amends: [missing]}\n"
    )
    with pytest.raises(ValueError, match="unknown sources"):
        load_manifest(manifest)


def test_the_real_manifest_is_valid() -> None:
    sources = load_manifest()
    assert len(sources) >= 30
    assert {s.kind for s in sources} >= {"regulation", "mitc", "card_terms"}


def test_merged_cells_are_repeated_where_they_span() -> None:
    # A fee table: column 1 holds one fee merged across the first two card rows, and the
    # header "Fees" spans columns 1-2. The last row has a genuinely empty cell.
    #   x: 0     10     20     30          top: 0, 10, 20, 30
    cells = [
        (0, 0, 10, 10),  # "Card"
        (10, 0, 30, 10),  # "Fees" (spans two columns)
        (0, 10, 10, 20),  # "Millennia"
        (10, 10, 20, 30),  # "₹1,000" (spans two rows)
        (20, 10, 30, 20),  # "3.5%"
        (0, 20, 10, 30),  # "Swiggy"
        (20, 20, 30, 30),  # "" (really empty)
        (0, 30, 10, 40),  # "IndianOil"
        (10, 30, 20, 40),  # "₹500"
        (20, 30, 30, 40),  # "2%"
    ]
    data: list[list[str | None]] = [
        ["Card", "Fees", None],
        ["Millennia", "₹1,000", "3.5%"],
        ["Swiggy", None, ""],
        ["IndianOil", "₹500", "2%"],
    ]

    filled = fill_merged_cells(cells, data)

    assert filled[0] == ["Card", "Fees", "Fees"]
    assert filled[2] == ["Swiggy", "₹1,000", ""]  # merged fee repeated; empty cell stays empty
    assert filled[3] == ["IndianOil", "₹500", "2%"]


def test_a_paragraph_number_alone_on_its_line_starts_a_structural_chunk() -> None:
    # Regression (2026-11-22): the 2025 Directions print some paragraph numbers on their own line
    # ("36." then the text), which hid ¶8, 36, 45, ... from the chunker.
    raw = (
        "Chapter IV – Reporting\n35. Card-issuers shall report to CICs.\n36.\n"
        "Before reporting a cardholder as a defaulter, the card-issuer shall give notice.\n"
    )
    assert "36. Before reporting" in normalize_lines(raw)
    chunks = structural_chunks(_doc(normalize_lines(raw)), min_chars=0)
    by_para = {pid: c for c in chunks for pid in c.para_ids}
    assert "36" in by_para
    assert by_para["36"].text.startswith("36. Before reporting")
    # Years and amounts on their own line are not paragraph numbers.
    assert normalize_lines("2026.\nNext line") == "2026.\nNext line"
