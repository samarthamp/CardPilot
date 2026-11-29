"""Router-train split and dev set: the overlap check, templates, filters, the loader.

The last tests check the committed files themselves (skipped while they do not exist): they load
into the learned router's training path, and they share no template id, chunk id or
near-duplicate question with golden set v1's drafts or with each other.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cardpilot.config import resolve_path
from cardpilot.evaluation.golden import router_train as rt
from cardpilot.evaluation.golden import t2, t3, t5
from cardpilot.evaluation.golden.draft import Candidate
from cardpilot.evaluation.schema import GoldenItem, save_golden
from cardpilot.router.learned import LABELS, LearnedRouter, training_data


def _item(
    qid: str,
    question: str,
    *,
    qtype: str = "T1",
    stores: Sequence[str] = ("vector",),
    evidence: Sequence[str] = ("chunk:doc:structural:0001",),
    template_id: str | None = None,
    meta: dict[str, Any] | None = None,
) -> GoldenItem:
    abstain = qtype == "T6"
    return GoldenItem.model_validate(
        {
            "qid": qid,
            "type": qtype,
            "question": question,
            "gold": {
                "answer": "a",
                "value": None,
                "value_type": "none" if abstain else "text",
                "evidence_ids": [] if abstain else list(evidence),
                "stores": [] if abstain else list(stores),
                "abstain": abstain,
            },
            "template_id": template_id,
            "meta": meta or {},
        }
    )


# ---------------------------------------------------------------------------------------------
# The overlap check
# ---------------------------------------------------------------------------------------------


def test_overlap_finds_each_kind_of_sharing() -> None:
    v1 = [
        _item("a", "How much is the late fee on my HDFC Millennia card?", template_id="t3-x.a"),
        _item(
            "b",
            "Can my bank close my card without telling me?",
            evidence=["chunk:doc:structural:0002"],
            meta={"span_chunk_ids": ["doc:fixed:0009"]},
        ),
    ]
    clean = _item(
        "c", "Which cards give airport lounge access?", evidence=["chunk:doc:structural:0005"]
    )
    report = rt.overlap([clean], v1)
    assert rt.overlap_counts(report) == {"template_ids": 0, "chunk_ids": 0, "near_duplicates": 0}

    shared_template = _item("d", "Totally different words here", template_id="t3-x.a")
    shared_span = _item(
        "e",
        "Something else entirely",
        evidence=["chunk:x:structural:0001"],
        meta={"span_chunk_ids": ["doc:fixed:0009"]},
    )
    twin = _item(
        "f",
        "how much is the late fee on my HDFC Millennia card",
        evidence=["chunk:z:structural:0003"],
    )
    report = rt.overlap([shared_template, shared_span, twin], v1)
    assert report["template_ids"] == ["t3-x.a"]
    assert report["chunk_ids"] == ["doc:fixed:0009", "doc:structural:0001"]
    assert [d["qid"] for d in report["near_duplicates"]] == ["f"]


def test_withheld_chunks_are_reported_but_are_not_evidence() -> None:
    v1 = [_item("a", "First question about fees", evidence=["chunk:fee:structural:0001"])]
    mine = _item(
        "b",
        "Was the forex markup on my card right?",
        qtype="T5",
        stores=["sql", "graph", "vector"],
        evidence=["sql:transactions:t1"],
        meta={"withheld_chunk_ids": ["fee:structural:0001"]},
    )
    report = rt.overlap([mine], v1)
    assert rt.overlap_counts(report)["chunk_ids"] == 0
    assert report["withheld_shared_chunk_ids"] == ["fee:structural:0001"]


def test_item_chunk_ids_reads_t4_versions() -> None:
    item = _item(
        "a",
        "q",
        qtype="T4",
        stores=["graph", "vector"],
        evidence=["kg:Clause:x#1"],
        meta={"versions": [{"chunk_ids": ["x:s:1"]}, {"chunk_ids": ["x:s:2"]}]},
    )
    assert rt.item_chunk_ids(item) == {"x:s:1", "x:s:2"}


# ---------------------------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------------------------

_SLOT = re.compile(r"\{(\w+)\}")


@pytest.mark.parametrize("family", [*t2.FAMILIES, *t3.FAMILIES, *t5.FAMILIES], ids=lambda f: f.id)
def test_router_and_dev_templates_are_new_and_fill_from_the_family_slots(family: Any) -> None:
    reserved = rt.reserved_template(family)
    assert reserved.id not in family.v1
    assert reserved.id.endswith(".c")
    if family.id in rt.DEV_TEXTS:
        dev = rt.dev_template(family)
        assert dev.id == f"{family.id}.d"
        assert dev.id not in {t.id for t in family.templates}
        known = {s for t in family.templates for s in _SLOT.findall(t.text)}
        assert set(_SLOT.findall(dev.text)) <= known


def test_keep_for_drops_strings_the_template_does_not_contain() -> None:
    text = "What's the total of my late payment fees in Q1 2026, GST included?"
    assert rt.keep_for(text, ["Q1 2026", "including GST"], ["GST included"]) == [
        "Q1 2026",
        "GST included",
    ]


def test_v1_slices_are_recognised_through_v1_templates() -> None:
    fam = t3.FAMILY_BY_ID["t3-cat-spend"]
    slots = {"category": "groceries", "period": "March 2026"}
    v1_texts = {rt.normalize_question(fam.template("t3-cat-spend.a").text.format(**slots))}
    assert rt.uses_v1_slots(fam, slots, v1_texts)
    assert not rt.uses_v1_slots(fam, {**slots, "period": "April 2026"}, v1_texts)


# ---------------------------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------------------------


def _cand(local_id: str, question: str, **meta: Any) -> Candidate:
    return Candidate(local_id, "T3", question, "a", 1.0, "number", ["sql:x:1"], ["sql"], meta=meta)


def test_a_colliding_paraphrase_falls_back_to_its_template_text() -> None:
    ref = rt.Reference.from_items(
        "v1", [_item("v", "How much did I spend on groceries in March 2026?")]
    )
    para = _cand(
        "p",
        "how much did I spend on groceries in March 2026",
        template_text="Groceries total for Q2 2026 please",
        paraphrased=True,
    )
    plain = _cand("q", "How much did I spend on groceries in March 2026?")
    fine = _cand("r", "Which category took most of my money in Q1 2026?")
    rt.reject_twins([para, plain, fine], ref)
    assert not para.rejected
    assert para.question == "Groceries total for Q2 2026 please"
    assert "paraphrase_collision" in para.meta["flags"]
    assert plain.rejection is not None
    assert plain.rejection.reason_code == "DUPLICATE"
    assert not fine.rejected


def test_reject_shared_chunks_looks_at_span_chunks_too() -> None:
    a = Candidate("a", "T1", "q", "a", None, "text", ["chunk:d:s:1"], ["vector"])
    b = Candidate(
        "b",
        "T1",
        "q2",
        "a",
        None,
        "text",
        ["chunk:d:s:2"],
        ["vector"],
        meta={"span_chunk_ids": ["d:f:9"]},
    )
    rt.reject_shared_chunks([a, b], {"d:f:9"})
    assert not a.rejected
    assert b.rejected


def test_balanced_round_robins_over_pools() -> None:
    pools = {"x": [1, 2, 3, 4], "y": [10], "z": [20, 21]}
    assert rt.balanced(pools, 5) == [1, 10, 20, 2, 21]
    assert rt.balanced(pools, 99) == [1, 10, 20, 2, 21, 3, 4]


class _Corpus:
    def __init__(self, text: str) -> None:
        self.text = text.lower()

    def chunks_containing(self, term: str, source_ids: Sequence[str] = ()) -> list[str]:
        return ["c1"] if term.lower() in self.text else []


def test_t6_candidates_need_a_guard_absent_from_the_corpus() -> None:
    corpus = _Corpus("the hdfc millennia card gives 5% cashback")
    raw = [
        {
            "template": "nonexistent-card",
            "question": "What is the fee on the HDFC Aurora card?",
            "subject": "the HDFC Aurora card",
            "guard_terms": ["Aurora"],
        },
        {
            "template": "uncovered-card",
            "question": "Does the Millennia card have a fee?",
            "subject": "Millennia",
            "guard_terms": ["Millennia"],
        },
        {
            "template": "out-of-domain",
            "question": "Best FD?",
            "subject": "FDs",
            "guard_terms": ["card"],
        },
        {"template": "bogus", "question": "x", "subject": "y", "guard_terms": ["z"]},
    ]
    cands = rt.t6_candidates(raw, corpus)  # type: ignore[arg-type]
    assert len(cands) == 3
    assert not cands[0].rejected
    assert cands[0].template_id == "t6-nonexistent-card.c"
    assert cands[1].rejected
    assert cands[2].rejected
    assert cands[0].answer.startswith("Abstain:")


# ---------------------------------------------------------------------------------------------
# The learned router's training path
# ---------------------------------------------------------------------------------------------


class HashEncoder:
    name = "hash-test"

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray[Any, Any]:
        rows = []
        for t in texts:
            v = np.zeros(64, dtype=np.float32)
            for w in t.lower().split():
                v[hash(w) % 64] += 1.0
            rows.append(v / (np.linalg.norm(v) or 1.0))
        return np.asarray(rows)


def test_training_data_reads_questions_and_stores(tmp_path: Path) -> None:
    items = [
        _item("a", "What does the RBI say about card closure?", stores=["vector"]),
        _item(
            "b",
            "Which cards have no annual fee?",
            qtype="T2",
            stores=["graph"],
            evidence=["kg:Card:x"],
        ),
        _item(
            "c", "How much did I spend on fuel?", qtype="T3", stores=["sql"], evidence=["sql:t:1"]
        ),
        _item("d", "What is the price of gold?", qtype="T6"),
    ]
    path = tmp_path / "rt.jsonl"
    save_golden(path, items)
    questions, labels = training_data(path)
    assert sorted(zip(questions, map(tuple, labels), strict=True)) == sorted(
        (i.question, tuple(i.gold.stores)) for i in items
    )
    router = LearnedRouter(HashEncoder(), lock=_NoLock()).fit(questions, labels)
    assert router.trained["label_counts"] == dict.fromkeys(LABELS, 1)


class _NoLock:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_: object) -> None:
        return None


# ---------------------------------------------------------------------------------------------
# The committed files
# ---------------------------------------------------------------------------------------------

V1 = resolve_path(Path("evals/golden/v1"))
ROUTER_TRAIN = V1 / rt.ROUTER_TRAIN_FILE
DEV = V1 / rt.DEV_FILE
needs_files = pytest.mark.skipif(
    not (ROUTER_TRAIN.exists() and DEV.exists() and (V1 / "draft").exists()),
    reason="router_train.jsonl / dev.jsonl not built yet",
)


@needs_files
def test_router_train_loads_into_the_learned_router_training_path() -> None:
    questions, labels = training_data(ROUTER_TRAIN)
    assert 700 <= len(questions) <= 900
    counts = {label: 0 for label in LABELS}
    for row in labels:
        for label in row or ["none"]:
            counts[label] += 1
    assert all(n >= 50 for n in counts.values()), counts
    router = LearnedRouter(HashEncoder(), lock=_NoLock()).fit(questions, labels)
    assert router.is_trained


@needs_files
def test_router_train_and_dev_are_disjoint_from_v1_and_each_other() -> None:
    from cardpilot.evaluation.schema import load_golden

    v1 = rt.load_v1(V1 / "draft")
    train, dev = load_golden(ROUTER_TRAIN), load_golden(DEV)
    zero = {"template_ids": 0, "chunk_ids": 0, "near_duplicates": 0}
    assert rt.overlap_counts(rt.overlap(train, v1)) == zero
    assert rt.overlap_counts(rt.overlap(dev, v1)) == zero
    assert rt.overlap_counts(rt.overlap(dev, train)) == zero
    assert 25 <= len(dev) <= 35
    assert all(i.gold.evidence_ids for i in dev if not i.gold.abstain)
