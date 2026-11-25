"""Citation post-processing (agent/citations.py): only retrieved evidence ids survive."""

from __future__ import annotations

from cardpilot.agent.citations import resolve_citations

RETRIEVED = [
    "chunk:hdfc-mitc:structural:0042",
    "chunk:rbi-cc-dc-directions-2025:structural:0007",
    "sql:transactions:t0001234",
    "sql:query:0123456789ab",
]


def test_exact_ids_are_kept_in_model_order() -> None:
    fix = resolve_citations(
        ["sql:transactions:t0001234", "chunk:hdfc-mitc:structural:0042"], RETRIEVED
    )
    assert fix.citations == ["sql:transactions:t0001234", "chunk:hdfc-mitc:structural:0042"]
    assert not fix.changed


def test_a_missing_chunk_prefix_is_restored() -> None:
    # The 2026-11-22 live check: the model dropped "chunk:".
    fix = resolve_citations(["hdfc-mitc:structural:0042"], RETRIEVED)
    assert fix.citations == ["chunk:hdfc-mitc:structural:0042"]
    assert fix.mapped == {"hdfc-mitc:structural:0042": "chunk:hdfc-mitc:structural:0042"}
    assert fix.dropped == []


def test_a_bare_record_key_maps_to_its_sql_id() -> None:
    fix = resolve_citations(["t0001234"], RETRIEVED)
    assert fix.citations == ["sql:transactions:t0001234"]


def test_wrapping_quotes_brackets_and_spaces_are_ignored() -> None:
    fix = resolve_citations([" [chunk:hdfc-mitc:structural:0042] ", "`t0001234`"], RETRIEVED)
    assert fix.citations == ["chunk:hdfc-mitc:structural:0042", "sql:transactions:t0001234"]
    assert len(fix.mapped) == 2


def test_unknown_ids_are_dropped_with_a_reason() -> None:
    fix = resolve_citations(
        ["chunk:axis-ace-mitc:structural:0001", "kg:Card:axis-ace", "made up"], RETRIEVED
    )
    assert fix.citations == []
    assert fix.dropped == [
        ("chunk:axis-ace-mitc:structural:0001", "unknown"),
        ("kg:Card:axis-ace", "unknown"),
        ("made up", "unknown"),
    ]


def test_an_ambiguous_partial_id_is_dropped() -> None:
    retrieved = ["chunk:a-doc:structural:0001", "chunk:b-doc:structural:0001"]
    fix = resolve_citations(["structural:0001", "0001"], retrieved)
    assert fix.citations == []
    assert fix.dropped == [("structural:0001", "ambiguous"), ("0001", "ambiguous")]


def test_a_suffix_must_start_at_a_colon_boundary() -> None:
    fix = resolve_citations(["42", "0042x", "mitc:structural:0042"], RETRIEVED)
    # "42" is not a whole segment of "…:0042"; "mitc:…" is not a whole segment of "hdfc-mitc:…".
    assert fix.citations == []
    assert [reason for _, reason in fix.dropped] == ["unknown", "unknown", "unknown"]


def test_empty_citations_are_dropped() -> None:
    fix = resolve_citations(["", "  "], RETRIEVED)
    assert fix.citations == []
    assert [reason for _, reason in fix.dropped] == ["empty", "empty"]


def test_duplicates_after_mapping_are_kept_once() -> None:
    fix = resolve_citations(
        ["chunk:hdfc-mitc:structural:0042", "hdfc-mitc:structural:0042", "t0001234", "t0001234"],
        RETRIEVED,
    )
    assert fix.citations == ["chunk:hdfc-mitc:structural:0042", "sql:transactions:t0001234"]


def test_nothing_retrieved_drops_everything() -> None:
    fix = resolve_citations(["chunk:hdfc-mitc:structural:0042"], [])
    assert fix.citations == []
    assert fix.dropped == [("chunk:hdfc-mitc:structural:0042", "unknown")]


def test_trace_event_records_kept_mapped_and_dropped() -> None:
    fix = resolve_citations(["hdfc-mitc:structural:0042", "nope"], RETRIEVED)
    assert fix.trace_event() == {
        "step": "citations",
        "kept": ["chunk:hdfc-mitc:structural:0042"],
        "mapped": {"hdfc-mitc:structural:0042": "chunk:hdfc-mitc:structural:0042"},
        "dropped": [{"citation": "nope", "reason": "unknown"}],
    }
