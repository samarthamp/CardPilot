"""Golden-set builders: parsing, batching, post-checks, T6 invariants, remap.

The LLM is a scripted FakeRunner-style double that answers by output schema (generator,
paraphraser or critic), so no live calls are made.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest

from cardpilot.config import BackoffSettings, LLMSettings, ModelRole
from cardpilot.evaluation.golden import t1, t4, t6
from cardpilot.evaluation.golden.corpus import Corpus, squash
from cardpilot.evaluation.golden.draft import (
    Candidate,
    dedupe,
    finalize,
    leakage_check,
    load_draft,
    longest_shared_run,
    parse_value,
    write_draft,
)
from cardpilot.evaluation.golden.llm import CallStats, apply_verdicts, critique
from cardpilot.evaluation.golden.remap import match_quote, remap_draft
from cardpilot.evaluation.schema import check_golden_set
from cardpilot.ingest.chunk import Chunk
from cardpilot.ingest.manifest import Source
from cardpilot.llm.client import LLMClient
from helpers import cli_payload, make_client

OPUS = "claude-opus-5-5"


# ---------------------------------------------------------------------------------------------
# Fixtures: a tiny corpus and a scripted CLI
# ---------------------------------------------------------------------------------------------


def _source(sid: str, kind: str, issuer: str | None = None) -> Source:
    return Source(
        id=sid,
        title=f"Title of {sid}",
        kind=kind,  # type: ignore[arg-type]
        publisher="x",
        url="https://example.org",
        format="html",
        issuer=issuer,
        licence_note="test",
    )


def _chunk(cid: str, text: str, para: str | None = None, strategy: str = "structural") -> Chunk:
    source, _, ordinal = cid.split(":")
    return Chunk(
        chunk_id=cid,
        source_id=source,
        strategy=strategy,  # type: ignore[arg-type]
        ordinal=int(ordinal),
        text=text,
        page_start=1,
        page_end=1,
        para_ids=[para] if para else [],
    )


LATE_FEE = (
    "Card-issuers shall levy late payment charges only when a credit card account remains past "
    "due for more than three days, computed from the payment due date in the statement. "
)
CLOSURE = (
    "Any request for closure of a credit card shall be honoured within seven working days by "
    "the card-issuer, subject to payment of all dues by the cardholder. "
)
CASHBACK = (
    "Cardholders earn five percent cashback on online spends and one percent on offline spends, "
    "and the maximum cashback in a statement cycle is capped at Rs 5,000 for every customer. "
)


@pytest.fixture
def corpus() -> Corpus:
    structural = [
        _chunk("rbi-cc-dc-directions-2025:structural:0001", LATE_FEE * 3, "23"),
        _chunk("rbi-cc-dc-directions-2025:structural:0002", CLOSURE * 3, "19"),
        _chunk("hdfc-mitc:structural:0000", CASHBACK * 3),
        _chunk("sbi-card-mitc:structural:0000", CLOSURE.replace("seven", "ten") * 3),
        _chunk(
            "rbi-kyc-master-direction:structural:0000", CASHBACK.replace("five", "six") * 3, "5"
        ),
    ]
    fixed = [_chunk("hdfc-mitc:fixed:0000", CASHBACK * 2, strategy="fixed")]
    sources = [
        _source("rbi-cc-dc-directions-2025", "regulation"),
        _source("hdfc-mitc", "mitc", "hdfc"),
        _source("sbi-card-mitc", "mitc", "sbi-card"),
        _source("rbi-kyc-master-direction", "regulation"),
    ]
    return Corpus(structural=structural, fixed=fixed, sources=sources)


@pytest.fixture
def settings(tmp_path: Path) -> LLMSettings:
    role = ModelRole(model=OPUS, effort="high")
    return LLMSettings(
        mode="live",
        max_concurrency=2,
        timeout_s=30,
        cache_path=tmp_path / "cache.sqlite",
        ledger_dir=tmp_path / "ledger",
        backoff=BackoffSettings(initial_s=1, max_s=4, max_total_s=10),
        roles={"generator": role, "critic": role, "paraphraser": role},
    )


class ScriptedRunner:
    """Answers each structured call according to its schema; records every call."""

    def __init__(
        self,
        generated: list[dict[str, Any]] | None = None,
        rejects: dict[str, str] | None = None,
        paraphrase: Any = None,
    ) -> None:
        self.generated = generated or []
        self.rejects = rejects or {}
        self.paraphrase = paraphrase or (lambda q: f"Quick question: {q}")
        self.calls: list[dict[str, Any]] = []

    def __call__(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        schema = json.loads(command[command.index("--json-schema") + 1])
        prompt = kwargs["input"]
        system = (
            command[command.index("--system-prompt") + 1] if "--system-prompt" in command else ""
        )
        self.calls.append({"schema": schema, "prompt": prompt, "system": system})
        props = schema["properties"]
        if "verdicts" in props:
            ids = re.findall(r'"id": "([^"]+)"', prompt)
            out: dict[str, Any] = {
                "verdicts": [
                    {
                        "id": i,
                        "verdict": "reject" if i in self.rejects else "keep",
                        "reason_code": self.rejects.get(i, "NONE"),
                        "note": "checked",
                    }
                    for i in ids
                ]
            }
        else:
            item = props["items"]["items"]["properties"]
            if "chunk_id" in item or "seed_id" in item:
                out = {"items": self.generated}
            else:  # paraphrase
                pairs = re.findall(r'\{"id": "([^"]+)", "question": "([^"]+)"', prompt)
                out = {"items": [{"id": i, "question": self.paraphrase(q)} for i, q in pairs]}
        payload = cli_payload(model=OPUS, result="", structured_output=out, num_turns=2)
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(payload), stderr="")


def _client(settings: LLMSettings, runner: ScriptedRunner) -> LLMClient:
    return make_client(settings, runner)  # type: ignore[arg-type]


def _cand(local_id: str, question: str, **kw: Any) -> Candidate:
    base: dict[str, Any] = {
        "type": "T1",
        "answer": "a",
        "value": None,
        "value_type": "text",
        "evidence_ids": ["chunk:hdfc-mitc:structural:0000"],
        "stores": ["vector"],
    }
    base.update(kw)
    return Candidate(local_id=local_id, question=question, **base)


# ---------------------------------------------------------------------------------------------
# Values, leakage, near-duplicates
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("vt", "raw", "expected"),
    [
        ("number", "500", ("number", 500, None)),
        ("number", '"₹1,500"', ("number", 1500.0, None)),
        ("bool", "false", ("bool", False, None)),
        ("date", '"2027-04-01"', ("date", "2027-04-01", None)),
        ("set", '["Fuel", "Rent"]', ("set", ["Fuel", "Rent"], None)),
        ("text", '"anything"', ("text", None, None)),
    ],
)
def test_parse_value_accepts_fitting_values(vt: str, raw: str, expected: tuple[Any, ...]) -> None:
    assert parse_value(vt, raw) == expected


@pytest.mark.parametrize(
    ("vt", "raw"),
    [
        ("number", '"many"'),
        ("date", '"April 2027"'),
        ("bool", '"yes"'),
        ("set", "[]"),
        ("number", "{bad"),
    ],
)
def test_parse_value_falls_back_to_free_text(vt: str, raw: str) -> None:
    value_type, value, problem = parse_value(vt, raw)
    assert (value_type, value) == ("text", None)
    assert problem


def test_longest_shared_run_ignores_stopwords() -> None:
    n, gram = longest_shared_run(
        "Can they levy late payment charges only when my account is overdue?", LATE_FEE
    )
    assert n == 4
    assert gram == "levy late payment charges"


def test_leakage_flags_long_copied_runs_only() -> None:
    leaky = _cand(
        "a",
        "Does the card-issuer honour any request for closure of a credit card?",
        support_text=CLOSURE,
    )
    clean = _cand("b", "How fast must my bank shut my card once I ask?", support_text=CLOSURE)
    leakage_check([leaky, clean])
    assert "leaky_ngram" in leaky.meta["flags"]
    assert "flags" not in clean.meta
    assert clean.meta["leak"]["longest_shared_run"] < 4


def test_dedupe_rejects_later_near_duplicates() -> None:
    items = [
        _cand("a", "What is the annual fee on the HDFC Millennia card?"),
        _cand("b", "What's the annual fee on the HDFC Millennia card?"),
        _cand("c", "How many lounge visits does the Axis Atlas card give?"),
    ]
    dedupe(items)
    assert [c.rejected for c in items] == [False, True, False]
    assert items[1].rejection is not None
    assert items[1].rejection.reason_code == "DUPLICATE"


# ---------------------------------------------------------------------------------------------
# T1: parsing, batching, end to end
# ---------------------------------------------------------------------------------------------


def _raw_t1(chunk_id: str, question: str, quote: str, **kw: Any) -> dict[str, Any]:
    raw = {
        "chunk_id": chunk_id,
        "question": question,
        "answer": "The answer.",
        "value_type": "text",
        "value_json": "null",
        "support_quote": quote,
    }
    raw.update(kw)
    return raw


def test_t1_parse_checks_the_quote_and_builds_evidence(corpus: Corpus) -> None:
    raws = [
        _raw_t1(
            "hdfc-mitc:structural:0000",
            "How much cashback can I get per cycle on HDFC?",
            "maximum cashback in a statement cycle is capped at Rs 5,000",
            value_type="number",
            value_json="5000",
        ),
        _raw_t1("hdfc-mitc:structural:0000", "Another one?", "this text is not in the chunk"),
        _raw_t1("nope:structural:0001", "Unknown chunk?", "x"),
    ]
    good, bad_quote, unknown = t1.parse_items(raws, corpus, "cards", {"hdfc-mitc:structural:0000"})
    assert not good.rejected
    assert good.evidence_ids == ["chunk:hdfc-mitc:structural:0000"]
    assert (good.value_type, good.value) == ("number", 5000)
    assert good.meta["span_chunk_ids"] == ["hdfc-mitc:fixed:0000", "hdfc-mitc:structural:0000"]
    assert bad_quote.rejection is not None
    assert bad_quote.rejection.reason_code == "NOT_SUPPORTED"
    assert "second_item_on_chunk" in bad_quote.meta["flags"]
    assert unknown.rejected
    assert unknown.evidence_ids == []


def test_t1_build_batches_groups_and_applies_the_critic(
    corpus: Corpus, settings: LLMSettings
) -> None:
    generated = [
        _raw_t1(
            "rbi-cc-dc-directions-2025:structural:0001",
            "If I pay two days late, can my bank charge me a late fee?",
            "only when a credit card account remains past due for more than three days",
            value_type="bool",
            value_json="false",
        ),
        _raw_t1(
            "rbi-cc-dc-directions-2025:structural:0002",
            "How quickly must my bank shut my card after I ask?",
            "honoured within seven working days",
        ),
    ]
    runner = ScriptedRunner(generated, rejects={"t1-002": "LEAKY"})
    client = _client(settings, runner)
    stats = CallStats()
    result = t1.build_t1(client, corpus, stats)

    gen_calls = [c for c in runner.calls if "chunk_id" in json.dumps(c["schema"])]
    critic_calls = [c for c in runner.calls if "verdicts" in c["schema"]["properties"]]
    # One generator call per planned batch; each group's calls share one system prompt.
    plan = t1.select_groups(corpus)
    assert len(gen_calls) == sum(len(g.calls) for g in plan)
    rbi_systems = {
        c["system"] for c in gen_calls if "directions-2025:structural:0001" in c["system"]
    }
    assert len(rbi_systems) == 1
    assert critic_calls
    assert stats.calls == len(runner.calls)
    # Every group's generator returned the same two items: duplicates are rejected by dedupe.
    # t1-002 is rejected by the critic; its twin from a later call survives dedupe instead.
    kept_q = sorted(i.question for i in result.kept)
    assert kept_q == [
        "How quickly must my bank shut my card after I ask?",
        "If I pay two days late, can my bank charge me a late fee?",
    ]
    reasons = {i.meta["local_id"]: i.meta["reject"]["reason_code"] for i in result.rejected}
    assert reasons["t1-002"] == "LEAKY"
    assert set(reasons.values()) == {"LEAKY", "DUPLICATE"}
    assert check_golden_set(result.kept) == []
    item = next(i for i in result.kept if i.gold.value_type == "bool")
    assert item.gold.stores == ["vector"]
    assert item.gold.value is False
    assert item.template_id is None
    assert item.source_ids == ["rbi-cc-dc-directions-2025"]
    assert item.meta["critic"]["verdict"] == "keep"


def test_critic_batches_by_size_and_flags_missing_verdicts(settings: LLMSettings) -> None:
    runner = ScriptedRunner()
    client = _client(settings, runner)
    items = [_cand(f"t1-{i:03d}", f"Question number {i} about something?") for i in range(1, 6)]
    critique(
        client,
        "T1",
        [("CONTEXT", items)],
        render=lambda c: json.dumps({"id": c.local_id}),
        batch_size=2,
    )
    assert len(runner.calls) == 3
    assert all(c.meta["critic"]["verdict"] == "keep" for c in items)
    lonely = _cand("t1-999", "Who?")
    apply_verdicts([lonely], [])
    assert "critic_missing" in lonely.meta["flags"]


# ---------------------------------------------------------------------------------------------
# T6
# ---------------------------------------------------------------------------------------------


def test_t6_items_are_abstain_items_with_no_evidence(corpus: Corpus, settings: LLMSettings) -> None:
    runner = ScriptedRunner(rejects={"t6-003": "AMBIGUOUS"})
    result = t6.build_t6(_client(settings, runner), corpus)
    assert len(result.kept) + len(result.rejected) == len(t6.instances())
    for item in [*result.kept, *result.rejected]:
        assert item.type == "T6"
        assert item.gold.abstain is True
        assert item.gold.value_type == "none"
        assert item.gold.value is None
        assert item.gold.stores == []
        assert item.gold.evidence_ids == []
        assert item.template_id in t6.TEMPLATES
        assert item.meta["nearest_chunk_ids"] is not None or item.meta.get("reject")
    assert any(i.meta["reject"]["reason_code"] == "AMBIGUOUS" for i in result.rejected)
    assert all(i.question.startswith("Quick question:") for i in result.kept)
    assert check_golden_set(result.kept) == []


def test_t6_paraphrase_that_drops_a_keep_string_falls_back(
    corpus: Corpus, settings: LLMSettings
) -> None:
    runner = ScriptedRunner(paraphrase=lambda q: q.replace("HDFC Zephyr", "this card"))
    result = t6.build_t6(_client(settings, runner), corpus)
    zephyr = [i for i in result.kept if "Zephyr" in i.meta["template_text"]]
    assert zephyr
    assert all("HDFC Zephyr" in i.question for i in zephyr)
    assert all("paraphrase_fallback" in i.meta["flags"] for i in zephyr)


def test_t6_corpus_guard_rejects_answerable_instances(corpus: Corpus) -> None:
    corpus.structural.append(
        _chunk("hdfc-mitc:structural:0001", "The HDFC Zephyr card earns 4 points per Rs 150.")
    )
    corpus.__dict__.pop("by_id", None)
    corpus.__dict__.pop("_squashed", None)
    rejected = [c for c in t6.make_candidates(corpus) if c.rejected]
    assert rejected
    assert all("Zephyr" in c.question for c in rejected)


# ---------------------------------------------------------------------------------------------
# T4 parsing
# ---------------------------------------------------------------------------------------------


def test_t4_parse_locates_quotes_and_keeps_both_clause_versions(corpus: Corpus) -> None:
    seed = t4.Seed(
        "a-23-5",
        "a",
        1,
        "hint",
        [
            t4.Version(
                "old",
                "rbi-cc-dc-directions-2025",
                "now",
                LATE_FEE,
                ["rbi-cc-dc-directions-2025:structural:0001"],
                key="rbi-cc-dc-directions-2025#23(5)",
            ),
            t4.Version(
                "new",
                "rbi-cc-dc-directions-2025",
                "2027",
                LATE_FEE,
                ["rbi-cc-dc-directions-2025:structural:0001"],
                key="rbi-cc-dc-directions-2025#23(5)@2027-04-01",
            ),
        ],
        None,
        ["graph", "vector"],
    )
    raw = {
        "seed_id": "a-23-5",
        "question": "If I pay 2 days late in May 2027, is there a late fee?",
        "answer": "No.",
        "value_type": "bool",
        "value_json": "false",
        "as_of_date": "2027-05-15",
        "quote_old": "more than three days",
        "quote_new": "",
    }
    bad = {**raw, "quote_old": "not in any chunk at all", "seed_id": "a-23-5"}
    good, missing = t4.parse_items([raw, bad], corpus, {"a-23-5": seed}, {"a-23-5"})
    assert not good.rejected
    assert good.evidence_ids == [
        "kg:Clause:rbi-cc-dc-directions-2025#23(5)",
        "kg:Clause:rbi-cc-dc-directions-2025#23(5)@2027-04-01",
        "chunk:rbi-cc-dc-directions-2025:structural:0001",
    ]
    assert good.meta["as_of_date"] == "2027-05-15"
    assert good.meta["support_quote"] == "more than three days"
    assert missing.rejection is not None
    assert missing.rejection.stage == "postcheck"
    result = finalize("T4", [good], corpus, graph_keys=lambda k: "@" not in k)
    assert result.kept[0].gold.stores == ["graph", "vector"]
    assert "kg_key_not_in_graph" in result.kept[0].meta["flags"]


def test_load_correspondences_reads_the_kg_extraction_file(tmp_path: Path) -> None:
    path = tmp_path / "extractions.jsonl"
    record = {
        "task": "correspondence",
        "output": {
            "correspondences": [
                {"old_para": "8(a)", "new_paras": ["19"], "change": "changed", "note": "n"}
            ]
        },
    }
    path.write_text(json.dumps(record) + "\n" + json.dumps({"task": "topics", "output": {}}) + "\n")
    assert t4.load_correspondences(path)["8(a)"]["new_paras"] == ["19"]
    assert t4.load_correspondences(tmp_path / "missing.jsonl") == {}


# ---------------------------------------------------------------------------------------------
# Files and remap
# ---------------------------------------------------------------------------------------------


def test_draft_files_round_trip_and_remap_follows_rechunking(
    corpus: Corpus, tmp_path: Path
) -> None:
    cand = _cand(
        "t1-001",
        "How much cashback can I get per cycle on HDFC?",
        meta={"support_quote": "capped at Rs 5,000", "chunk_id": "hdfc-mitc:structural:0000"},
    )
    rejected = _cand("t1-002", "Unrelated?", meta={"support_quote": "capped at Rs 5,000"})
    rejected.reject("critic", "UNREALISTIC", "nobody asks")
    result = finalize("T1", [cand, rejected], corpus, leak_check=False)
    write_draft(result, tmp_path)
    kept, rej = load_draft(tmp_path, "T1")
    assert [i.qid for i in kept] == [result.kept[0].qid]
    assert rej[0].meta["reject"] == {
        "stage": "critic",
        "reason_code": "UNREALISTIC",
        "note": "nobody asks",
    }

    # Re-chunk: the HDFC chunk moves to ordinal 0003.
    moved = corpus.get("hdfc-mitc:structural:0000").model_copy(
        update={"chunk_id": "hdfc-mitc:structural:0003", "ordinal": 3}
    )
    rechunked = Corpus(
        structural=[c for c in corpus.structural if c.source_id != "hdfc-mitc"] + [moved],
        fixed=corpus.fixed,
        sources=corpus.sources,
    )
    reports = remap_draft(tmp_path, rechunked, types=("T1",))
    assert reports["t1.jsonl"].changed == 1
    assert not reports["t1.jsonl"].issues
    kept, _ = load_draft(tmp_path, "T1")
    assert kept[0].gold.evidence_ids == ["chunk:hdfc-mitc:structural:0003"]
    assert kept[0].qid == result.kept[0].qid  # qids survive a remap


def test_match_quote_reports_spanning_and_missing_quotes() -> None:
    a = _chunk("doc-a:structural:0000", "The first part of a long provision says that the bank")
    b = _chunk("doc-a:structural:0001", "shall refund the amount within three working days.")
    c = Corpus(structural=[a, b])
    span = match_quote(c, "says that the bank shall refund the amount within three", ["doc-a"])
    assert span.status == "spans"
    assert span.chunk_ids == ["doc-a:structural:0000", "doc-a:structural:0001"]
    assert match_quote(c, "never written anywhere", ["doc-a"]).status == "missing"
    assert match_quote(c, "first part", ["doc-a"]).status == "ok"
    assert squash("A-b c") == "abc"
