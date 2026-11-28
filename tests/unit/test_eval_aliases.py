"""The catalog alias map for deterministic scoring: display names of cards and
categories score like their catalog-id gold, collisions fail loudly, merchants and wrong cards
stay wrong."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from cardpilot.agent.state import Answer
from cardpilot.catalog.schema import CATEGORIES, TARGET_CARDS
from cardpilot.cli import app
from cardpilot.config import REPO_ROOT
from cardpilot.evaluation.aliases import (
    ALIASES_PATH,
    AliasDataError,
    alias_table,
    build_alias_map,
    card_forms,
    catalog_alias_map,
)
from cardpilot.evaluation.golden.templated import SHORT_NAMES
from cardpilot.evaluation.metrics import (
    AliasMap,
    normalize_text,
    score_answer,
    score_categorical,
    score_set,
)
from cardpilot.evaluation.runner import ExperimentConfig
from cardpilot.evaluation.schema import Gold, Latency, ResultRecord, append_jsonl
from cardpilot.evaluation.summarize import summarize
from fixtures.fake_arms import GOLDEN_SMOKE, GOLDEN_SMOKE_SHA256

DRAFTS = REPO_ROOT / "evals" / "golden" / "v1" / "draft"


@pytest.fixture(scope="module")
def amap() -> AliasMap:
    return catalog_alias_map()


@pytest.mark.parametrize(
    ("form", "canonical"),
    [
        ("Swiggy HDFC Bank Credit Card", "hdfc-swiggy"),
        ("HDFC Swiggy", "hdfc-swiggy"),
        ("Swiggy card", "hdfc-swiggy"),
        ("HDFC Millennia", "hdfc-millennia"),
        ("Millennia", "hdfc-millennia"),
        ("HDFC Millenia", "hdfc-millennia"),
        ("HDFC Bank Millennia Credit Card", "hdfc-millennia"),
        ("The HDFC Millennia card", "hdfc-millennia"),
        ("Simply Click", "sbi-simplyclick"),
        ("SimplyCLICK SBI Card", "sbi-simplyclick"),
        ("SBI SimplyClick", "sbi-simplyclick"),
        ("MyZone", "axis-myzone"),
        ("MY Zone", "axis-myzone"),
        ("Axis Bank My Zone Credit Card", "axis-myzone"),
        ("Axis ACE", "axis-ace"),
        ("Amazon Pay ICICI Bank Credit Card", "icici-amazon-pay"),
        ("ICICI Amazon Pay", "icici-amazon-pay"),
        ("Cashback SBI Card", "sbi-cashback"),
        ("SBI Cashback", "sbi-cashback"),
        ("BPCL SBI", "sbi-bpcl"),
        ("IndianOil HDFC Bank Credit Card", "hdfc-indianoil"),
        ("Regalia Gold", "hdfc-regalia-gold"),
        ("groceries", "grocery"),
        ("Supermarkets", "grocery"),
        ("dining out", "dining"),
        ("restaurants", "dining"),
        ("online shopping", "online_shopping"),
        ("e-commerce", "online_shopping"),
        ("food delivery", "food_delivery"),
        ("utility bills", "utilities"),
        ("rent payments", "rent"),
        ("jewelry", "jewellery"),
        ("fuel spends", "fuel"),
    ],
)
def test_display_forms_resolve_to_ids(amap: AliasMap, form: str, canonical: str) -> None:
    assert amap.canonical(form) == normalize_text(canonical)
    assert amap.canonical(canonical) == normalize_text(canonical)  # the id is its own form


def test_every_catalog_name_short_name_and_category_resolves(amap: AliasMap) -> None:
    for card in yaml.safe_load(TARGET_CARDS.read_text(encoding="utf-8")):
        cid = card["card_id"]
        assert amap.canonical(card["name"]) == normalize_text(cid), card["name"]
        assert amap.canonical(SHORT_NAMES[cid]) == normalize_text(cid), SHORT_NAMES[cid]
    for cat in CATEGORIES:
        assert amap.canonical(cat) == normalize_text(cat)


@pytest.mark.parametrize(
    "text",
    [
        "Swiggy",
        "Zomato",
        "Flipkart",
        "BPCL",
        "Regalia",
        "HDFC Regalia",
        "cashback",
        "shopping",
        "food",
        "Some Unknown Card",
        "Name",
    ],
)
def test_unknown_and_reserved_pass_through(amap: AliasMap, text: str) -> None:
    assert amap.canonical(text) == normalize_text(text)


def test_card_forms_expansion() -> None:
    forms = card_forms("Swiggy HDFC Bank Credit Card", "hdfc")
    assert {"Swiggy HDFC", "Swiggy HDFC card", "Swiggy HDFC Bank credit card"} <= forms
    assert card_forms("Swiggy", "hdfc", bare=False) == {"Swiggy card", "Swiggy credit card"}


def test_alias_table_has_no_collisions_and_covers_everything() -> None:
    table = alias_table()
    assert set(SHORT_NAMES) <= set(table)
    assert set(CATEGORIES) <= set(table)
    assert len(build_alias_map()) == len(catalog_alias_map()) > 500


def _with(tmp_path: Path, edit: dict[str, object]) -> Path:
    data = yaml.safe_load(ALIASES_PATH.read_text(encoding="utf-8"))
    for dotted, value in edit.items():
        node = data
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node[key]
        node[leaf] = value
    path = tmp_path / "aliases.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        ({"cards.axis-ace.names": ["ACE", "Millennia"]}, "claimed by"),  # two cards
        ({"cards.hdfc-swiggy.names": ["Swiggy"]}, "claimed by"),  # a reserved merchant
        ({"categories.food_delivery": ["Swiggy"]}, "claimed by"),  # merchant → category
        ({"categories.dining": ["groceries"]}, "claimed by"),  # two categories
        ({"cards.no-such-card": {"names": ["X"]}}, "not in the catalog"),
    ],
)
def test_collisions_and_unknown_ids_raise(
    tmp_path: Path, edit: dict[str, object], message: str
) -> None:
    with pytest.raises(AliasDataError, match=message):
        alias_table(aliases_path=_with(tmp_path, edit))


def test_set_answer_in_display_names_scores_like_ids(amap: AliasMap) -> None:
    gold = ["hdfc-swiggy", "axis-ace", "sbi-simplyclick"]
    pred = ["Swiggy HDFC Bank Credit Card", "Axis Bank ACE Credit Card", "Simply Click SBI"]
    assert score_set(pred, gold, aliases=amap).correct
    assert score_set("HDFC Swiggy, Axis ACE, and SimplyCLICK", gold, aliases=amap).correct
    assert not score_set(pred, gold).correct  # without aliases they differ
    cats = score_answer(
        Answer(answer="", value=["groceries", "Utility bills", "telecom"]),
        Gold(answer="", value=["grocery", "utilities", "telecom"], value_type="set", stores=[]),
        aliases=amap,
    )
    assert cats.correct


def test_near_misses_still_score_wrong(amap: AliasMap) -> None:
    assert not score_categorical("HDFC Regalia Gold", "hdfc-millennia", aliases=amap).correct
    assert not score_categorical("HDFC Regalia", "hdfc-regalia-gold", aliases=amap).correct
    assert not score_categorical("Axis Atlas", "axis-ace", aliases=amap).correct
    assert not score_categorical("Swiggy", "hdfc-swiggy", aliases=amap).correct  # the merchant
    assert not score_categorical("Swiggy", "food_delivery", aliases=amap).correct
    assert not score_categorical("dining", "food_delivery", aliases=amap).correct
    assert not score_categorical("cashback", "sbi-cashback", aliases=amap).correct
    partial = score_set(
        ["HDFC Millennia", "Axis Atlas"], ["hdfc-millennia", "axis-ace"], aliases=amap
    )
    assert not partial.correct
    assert partial.partial == pytest.approx(0.5)
    assert partial.detail["missing"] == ["axis ace"]


def test_v1_draft_gold_values_and_labels_are_covered(amap: AliasMap) -> None:
    """Every text / set gold value in the v1 drafts canonicalises to itself, and every display
    label in ``meta.value_labels`` canonicalises to its gold id."""
    files = sorted(DRAFTS.glob("t*.jsonl"))
    if not files:
        pytest.skip("v1 golden drafts are absent")
    n_values = n_labels = 0
    bad: list[str] = []
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            gold, meta = row["gold"], row.get("meta") or {}
            value = gold.get("value")
            if gold.get("value_type") in ("set", "text") and value is not None:
                for v in value if isinstance(value, list) else [value]:
                    n_values += 1
                    if amap.canonical(v) != normalize_text(v):
                        bad.append(f"{path.name}: gold {v!r} → {amap.canonical(v)!r}")
            for cid, label in (meta.get("value_labels") or {}).items():
                n_labels += 1
                if amap.canonical(label) != normalize_text(cid):
                    bad.append(f"{path.name}: label {label!r} → {amap.canonical(label)!r} ≠ {cid}")
    assert not bad, "\n".join(bad)
    assert n_values > 0


# --- wiring: summarize and `cardpilot eval summarize` -------------------------------------------


@pytest.fixture
def display_config(tmp_path: Path) -> ExperimentConfig:
    """Arm A1 answers smoke-02 (gold ``["hdfc-millennia", "sbi-cashback"]``) with display names
    and smoke-03 (gold ``["amazon-pay-icici"]``) with a wrong card."""
    cfg = ExperimentConfig.model_validate(
        {
            "name": "s",
            "golden": str(GOLDEN_SMOKE),
            "golden_sha256": GOLDEN_SMOKE_SHA256,
            "arms": ["A1"],
            "output_dir": str(tmp_path / "raw"),
            "summary_dir": str(tmp_path / "summary"),
        }
    )
    answers = {
        "smoke-02": Answer(
            answer="x", value=["HDFC Bank Millennia Credit Card", "Cashback SBI Card"]
        ),
        "smoke-03": Answer(answer="x", value=["HDFC Millennia"]),
    }
    for qid, answer in answers.items():
        append_jsonl(
            cfg.arm_file("A1"),
            ResultRecord(exp="s", arm="A1", qid=qid, answer=answer, latency_ms=Latency(total=1.0)),
        )
    return cfg


def test_summarize_uses_catalog_aliases_by_default(display_config: ExperimentConfig) -> None:
    summary = summarize(display_config)
    a1 = summary["arms"]["A1"]
    assert (a1["n_scored"], a1["n_correct"]) == (2, 1)  # display names right, wrong card wrong
    assert summary["scoring"]["aliases"] == "catalog"
    assert summary["scoring"]["n_aliases"] == len(catalog_alias_map())
    assert summary["scoring"]["aliases_sha256"] == catalog_alias_map().digest()

    plain = summarize(display_config, aliases=None)
    assert plain["arms"]["A1"]["n_correct"] == 0
    assert plain["scoring"] == {"aliases": "none", "n_aliases": 0, "aliases_sha256": None}
    custom = summarize(display_config, aliases=AliasMap({"x": ["y"]}))
    assert custom["scoring"]["aliases"] == "custom"


def test_cli_summarize_aliases_flag(display_config: ExperimentConfig, tmp_path: Path) -> None:
    config_file = tmp_path / "s.yaml"
    config_file.write_text(yaml.safe_dump(display_config.model_dump(mode="json")))
    summary_json = display_config.results_dir / "summary.json"

    result = CliRunner().invoke(app, ["eval", "summarize", str(config_file)])
    assert result.exit_code == 0, result.output
    assert json.loads(summary_json.read_text())["arms"]["A1"]["n_correct"] == 1
    assert "alias map" in (display_config.results_dir / "summary.md").read_text()

    result = CliRunner().invoke(app, ["eval", "summarize", str(config_file), "--no-aliases"])
    assert result.exit_code == 0, result.output
    data = json.loads(summary_json.read_text())
    assert data["arms"]["A1"]["n_correct"] == 0
    assert data["scoring"]["aliases"] == "none"
