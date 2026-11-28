"""Experiment summary: scores, CIs, paired tests, cost.

:func:`summarize` loads an experiment's golden set and every arm's records, scores each record
with :func:`~cardpilot.evaluation.metrics.score_item`, and reports per arm:

* accuracy overall and per question type with Wilson 95% CIs, plus cluster-robust (CR1) CIs
  clustered by template and by source document (``GoldenItem.cluster_key``);
* abstention precision / recall / F1 (positives: the T6 items), routing scores where the arm
  records a ``route``, mean retrieval metrics and citation precision;
* system metrics: calls, tokens, notional $, cost per correct answer, latency p50/p95.

Planned comparisons (``comparisons`` in the experiment YAML) get an exact McNemar test on the
items both arms scored, Holm-adjusted across the family, plus paired bootstrap CIs for the
accuracy, notional-$ and latency differences.

**Denominators.** Accuracy is over *decided* items: those with a record and a deterministic
verdict. A failed run (``error``) counts as incorrect. Free-text items wait for the judge and are
counted as ``pending`` (``judged`` can supply their verdicts); items without a record yet are
``missing``. Cost per correct answer divides all of an arm's spend by its correct answers.

**Aliases.** By default set and categorical answers are compared through the catalog alias map
(:func:`~cardpilot.evaluation.aliases.catalog_alias_map`), so "Swiggy HDFC Bank Credit Card" scores
like the gold id ``hdfc-swiggy`` and "groceries" like ``grocery``. ``aliases=None`` turns it off;
the summary's ``scoring`` block records which map was used.

Writes ``<summary_dir>/summary.json`` and ``summary.md`` (default ``evals/results/<exp>/``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

from cardpilot.agent.state import Store
from cardpilot.config import REPO_ROOT

from .aliases import catalog_alias_map
from .metrics import (
    AliasMap,
    ItemScore,
    Resolver,
    abstention_scores,
    routing_scores,
    score_item,
    system_metrics,
)
from .runner import ExperimentConfig, load_arm_records, read_provenance
from .schema import QUESTION_TYPES, GoldenItem, ResultRecord, golden_file_sha256, load_golden
from .stats import (
    cluster_robust_mean,
    holm_adjust,
    mcnemar_exact,
    paired_bootstrap_diff,
    wilson_interval,
)

CONFIDENCE: Final = 0.95
BOOTSTRAP_RESAMPLES: Final = 10_000
BOOTSTRAP_SEED: Final = 0
ClusterBy = Literal["template", "source"]
AliasChoice = AliasMap | Literal["catalog"] | None
CLUSTER_BYS: Final[tuple[ClusterBy, ...]] = ("template", "source")


def _display(path: Path) -> str:
    """A repo-relative path for reports, so summaries carry no machine-specific prefix."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _round(value: float | None, digits: int = 6) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return round(value, digits)


def _wilson(successes: int, n: int) -> dict[str, Any] | None:
    if n == 0:
        return None
    ci = wilson_interval(successes, n, CONFIDENCE)
    return {
        "successes": successes,
        "n": n,
        "estimate": _round(ci.estimate),
        "low": _round(ci.low),
        "high": _round(ci.high),
    }


def _cluster_ci(values: Sequence[float], clusters: Sequence[str]) -> dict[str, Any] | None:
    if len(set(clusters)) < 2:
        return None
    res = cluster_robust_mean(values, clusters, confidence=CONFIDENCE)
    return {
        "estimate": _round(res.estimate),
        "se": _round(res.se),
        "low": _round(res.low),
        "high": _round(res.high),
        "n": res.n,
        "n_clusters": res.n_clusters,
        "naive_se": _round(res.naive_se),
        "design_effect": _round(res.design_effect),
    }


def _bootstrap(a: Sequence[float], b: Sequence[float]) -> dict[str, Any] | None:
    if not a:
        return None
    res = paired_bootstrap_diff(
        a, b, n_resamples=BOOTSTRAP_RESAMPLES, confidence=CONFIDENCE, seed=BOOTSTRAP_SEED
    )
    return {"estimate": _round(res.estimate), "low": _round(res.low), "high": _round(res.high)}


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _verdict(score: ItemScore, judged: Mapping[tuple[str, str], bool] | None) -> bool | None:
    if score.score.correct is not None:
        return score.score.correct
    if judged is not None:
        return judged.get((score.arm, score.qid))
    return None


def _arm_summary(
    arm: str,
    items: Sequence[GoldenItem],
    records: Mapping[str, ResultRecord],
    *,
    aliases: AliasMap | None,
    resolver: Resolver | None,
    judged: Mapping[tuple[str, str], bool] | None,
) -> tuple[dict[str, Any], dict[str, bool | None]]:
    """One arm's section of the summary, and its verdict per qid (None: pending)."""
    present = [i for i in items if i.qid in records]
    scores = {
        i.qid: score_item(i, records[i.qid], aliases=aliases, resolver=resolver) for i in present
    }
    verdicts = {q: _verdict(s, judged) for q, s in scores.items()}
    decided = [i for i in present if verdicts[i.qid] is not None]
    correct = [i for i in decided if verdicts[i.qid]]

    by_type: dict[str, Any] = {}
    for qtype in QUESTION_TYPES:
        of_type = [i for i in items if i.type == qtype]
        if not of_type:
            continue
        t_present = [i for i in of_type if i.qid in records]
        t_decided = [i for i in t_present if verdicts[i.qid] is not None]
        t_correct = sum(bool(verdicts[i.qid]) for i in t_decided)
        by_type[qtype] = {
            "n_items": len(of_type),
            "n_missing": len(of_type) - len(t_present),
            "n_pending": len(t_present) - len(t_decided),
            "n_errors": sum(bool(records[i.qid].error) for i in t_present),
            "n_scored": len(t_decided),
            "n_correct": t_correct,
            "accuracy": _wilson(t_correct, len(t_decided)),
        }

    values = [1.0 if verdicts[i.qid] else 0.0 for i in decided]
    cluster: dict[str, Any] = {}
    for by in CLUSTER_BYS:
        cluster[by] = _cluster_ci(values, [i.cluster_key(by) for i in decided]) if decided else None

    abstention: dict[str, Any] | None = None
    if present:
        ab = abstention_scores(
            [bool(scores[i.qid].abstained) for i in present], [i.gold.abstain for i in present]
        )
        abstention = {k: _round(v) if isinstance(v, float) else v for k, v in asdict(ab).items()}

    routed = [i for i in present if records[i.qid].route is not None]
    routing: dict[str, Any] | None = None
    if routed:
        rs = routing_scores(
            [records[i.qid].route or [] for i in routed], [i.gold.stores for i in routed]
        )
        per_store: dict[Store, Any] = {
            store: {k: _round(v) if isinstance(v, float) else v for k, v in asdict(s).items()}
            for store, s in rs.per_store.items()
        }
        routing = {
            "n": rs.n,
            "exact_set_accuracy": _round(rs.exact_set_accuracy),
            "per_store": per_store,
        }

    retrieval_keys = sorted({k for s in scores.values() if s.retrieval for k in s.retrieval})
    retrieval = {
        k: _round(_mean([s.retrieval[k] for s in scores.values() if s.retrieval is not None]))
        for k in retrieval_keys
    }
    cit = [s.citation_precision for s in scores.values() if s.citation_precision is not None]

    system: dict[str, Any] | None = None
    if present:
        sm = system_metrics([records[i.qid] for i in present], verdicts)
        system = {k: _round(v) if isinstance(v, float) else v for k, v in asdict(sm).items()}

    section = {
        "arm": arm,
        "n_items": len(items),
        "n_records": len(present),
        "n_missing": len(items) - len(present),
        "n_errors": sum(bool(records[i.qid].error) for i in present),
        "n_pending": len(present) - len(decided),
        "n_scored": len(decided),
        "n_correct": len(correct),
        "accuracy": _wilson(len(correct), len(decided)),
        "accuracy_cluster_robust": cluster,
        "by_type": by_type,
        "abstention": abstention,
        "routing": routing,
        "retrieval_means": retrieval or None,
        "citation_precision_mean": _round(_mean(cit)),
        "system": system,
        "pending_qids": sorted(q for q in scores if verdicts[q] is None),
        "error_qids": sorted(q for q in scores if records[q].error),
    }
    return section, verdicts


def _comparisons(
    pairs: Sequence[tuple[str, str]],
    items: Sequence[GoldenItem],
    verdicts: Mapping[str, Mapping[str, bool | None]],
    records: Mapping[str, Mapping[str, ResultRecord]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for a, b in pairs:
        va, vb = verdicts.get(a, {}), verdicts.get(b, {})
        paired = [i.qid for i in items if va.get(i.qid) is not None and vb.get(i.qid) is not None]
        xa = [bool(va[q]) for q in paired]
        xb = [bool(vb[q]) for q in paired]
        both = [i.qid for i in items if i.qid in records.get(a, {}) and i.qid in records.get(b, {})]
        ra, rb = records.get(a, {}), records.get(b, {})
        test = mcnemar_exact(xa, xb)
        out.append(
            {
                "a": a,
                "b": b,
                "n_paired": len(paired),
                "accuracy_a": _round(_mean([float(x) for x in xa])),
                "accuracy_b": _round(_mean([float(x) for x in xb])),
                "mcnemar": {"b": test.b, "c": test.c, "p_value": _round(test.p_value)},
                "accuracy_diff": _bootstrap([float(x) for x in xa], [float(x) for x in xb]),
                "notional_usd_diff": _bootstrap(
                    [ra[q].notional_usd for q in both], [rb[q].notional_usd for q in both]
                ),
                "latency_total_ms_diff": _bootstrap(
                    [ra[q].latency_ms.total for q in both], [rb[q].latency_ms.total for q in both]
                ),
            }
        )
    adjusted = holm_adjust([c["mcnemar"]["p_value"] for c in out])
    for comparison, p in zip(out, adjusted, strict=True):
        comparison["mcnemar"]["p_holm"] = _round(p)
    return out


def resolve_aliases(aliases: AliasChoice) -> tuple[AliasMap | None, dict[str, Any]]:
    """The alias map to score with, and its ``scoring`` record for the summary."""
    if isinstance(aliases, str):
        if aliases != "catalog":
            raise ValueError(f"unknown alias map {aliases!r}")
        amap: AliasMap | None = catalog_alias_map()
    else:
        amap = aliases
    source = "none" if amap is None else ("catalog" if isinstance(aliases, str) else "custom")
    return amap, {
        "aliases": source,
        "n_aliases": 0 if amap is None else len(amap),
        "aliases_sha256": None if amap is None else amap.digest(),
    }


def summarize(
    config: ExperimentConfig,
    *,
    aliases: AliasChoice = "catalog",
    resolver: Resolver | None = None,
    judged: Mapping[tuple[str, str], bool] | None = None,
) -> dict[str, Any]:
    """The summary of an experiment as a JSON-ready dict (see the module docstring).

    ``aliases``: ``"catalog"`` (default) for the catalog alias map, an :class:`AliasMap`, or
    ``None`` for plain normalised comparison."""
    amap, scoring = resolve_aliases(aliases)
    golden_path = config.golden_path
    golden = load_golden(golden_path)
    items = config.filters.apply(golden)
    selected = {i.qid for i in items}

    arms: dict[str, Any] = {}
    verdicts: dict[str, dict[str, bool | None]] = {}
    records: dict[str, dict[str, ResultRecord]] = {}
    extra: dict[str, int] = {}
    for arm in config.arm_ids:
        loaded = load_arm_records(config.arm_file(arm), exp=config.name, arm=arm)
        extra[arm] = len(set(loaded) - selected)
        records[arm] = {q: r for q, r in loaded.items() if q in selected}
        arms[arm], verdicts[arm] = _arm_summary(
            arm, items, records[arm], aliases=amap, resolver=resolver, judged=judged
        )
        arms[arm]["n_records_outside_selection"] = extra[arm]

    runs = read_provenance(config.raw_dir)
    starts = [r for r in runs if r.get("event") == "start"]
    return {
        "exp": config.name,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "golden": {
            "path": _display(golden_path),
            "sha256": golden_file_sha256(golden_path),
            "frozen_sha256": config.golden_sha256,
            "n_items_selected": len(items),
            "n_by_type": {t: sum(i.type == t for i in items) for t in QUESTION_TYPES},
        },
        "confidence": CONFIDENCE,
        "scoring": scoring,
        "accuracy_denominator": "decided items (pending and missing excluded; errors = wrong)",
        "arms": arms,
        "comparisons": _comparisons(config.comparisons, items, verdicts, records),
        "runs": {
            "n_runs": len(starts),
            "golden_sha256s": sorted({str(r.get("golden_sha256")) for r in starts}),
            "package_sha256s": sorted({str(r.get("package_sha256")) for r in starts}),
            "cli_versions": sorted({v for r in starts for v in r.get("cli_versions", [])}),
            "first_started_at": starts[0].get("started_at") if starts else None,
            "last_started_at": starts[-1].get("started_at") if starts else None,
        },
    }


# ---------------------------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------------------------


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{100 * value:.1f}"


def _acc_cell(acc: Mapping[str, Any] | None, *, with_n: bool = False) -> str:
    if acc is None:
        return "–"
    cell = f"{_pct(acc['estimate'])} [{_pct(acc['low'])}, {_pct(acc['high'])}]"
    return f"{cell} (n={acc['n']})" if with_n else cell


def _ci_cell(ci: Mapping[str, Any] | None) -> str:
    if ci is None:
        return "–"
    return f"[{_pct(max(0.0, ci['low']))}, {_pct(min(1.0, ci['high']))}]"


def _num(value: float | None, fmt: str) -> str:
    return "–" if value is None else format(value, fmt)


def _aliases_note(scoring: Mapping[str, Any] | None) -> str:
    if not scoring:
        return ""
    if scoring.get("aliases") == "none":
        return " Card and category answers compared without aliases."
    return (
        f" Card and category answers compared through the {scoring['aliases']} alias map"
        f" ({scoring['n_aliases']} forms)."
    )


def to_markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        f"# Experiment `{summary['exp']}`",
        "",
        f"Golden set: `{summary['golden']['path']}` (sha256 `{summary['golden']['sha256'][:12]}…`,"
        f" {summary['golden']['n_items_selected']} items). Accuracy in % with Wilson 95% CIs over"
        " decided items; errors count as wrong; pending = waiting for the judge."
        + _aliases_note(summary.get("scoring")),
        "",
        "## Accuracy",
        "",
        "| Arm | Scored | Correct | Accuracy [95% CI] | CR CI (template) | CR CI (source) "
        "| Pending | Errors | Missing |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    arms: Mapping[str, Any] = summary["arms"]
    for arm, s in arms.items():
        cr = s["accuracy_cluster_robust"]
        lines.append(
            f"| {arm} | {s['n_scored']} | {s['n_correct']} | {_acc_cell(s['accuracy'])} "
            f"| {_ci_cell(cr['template'])} | {_ci_cell(cr['source'])} | {s['n_pending']} "
            f"| {s['n_errors']} | {s['n_missing']} |"
        )

    types = [t for t in QUESTION_TYPES if summary["golden"]["n_by_type"].get(t)]
    if types:
        lines += ["", "## Accuracy by question type", ""]
        lines.append("| Arm | " + " | ".join(types) + " |")
        lines.append("|---|" + "---|" * len(types))
        for arm, s in arms.items():
            cells = [
                _acc_cell(s["by_type"][t]["accuracy"], with_n=True) if t in s["by_type"] else "–"
                for t in types
            ]
            lines.append(f"| {arm} | " + " | ".join(cells) + " |")

    if summary["comparisons"]:
        lines += [
            "",
            "## Planned comparisons (exact McNemar, Holm-adjusted)",
            "",
            "| A vs B | Paired n | b (A only) | c (B only) | p | p (Holm) | Δ accuracy [95% CI] |",
            "|---|---|---|---|---|---|---|",
        ]
        for c in summary["comparisons"]:
            diff = c["accuracy_diff"]
            dcell = (
                "–"
                if diff is None
                else f"{_pct(diff['estimate'])} [{_pct(diff['low'])}, {_pct(diff['high'])}]"
            )
            m = c["mcnemar"]
            lines.append(
                f"| {c['a']} vs {c['b']} | {c['n_paired']} | {m['b']} | {m['c']} "
                f"| {m['p_value']:.4f} | {m['p_holm']:.4f} | {dcell} |"
            )

    lines += [
        "",
        "## Abstention (positives: T6) and routing",
        "",
        "| Arm | Abst. P | Abst. R | Abst. F1 | Route exact | Citation precision |",
        "|---|---|---|---|---|---|",
    ]
    for arm, s in arms.items():
        ab = s["abstention"] or {}
        rt = s["routing"]
        lines.append(
            f"| {arm} | {_pct(ab.get('precision'))} | {_pct(ab.get('recall'))} "
            f"| {_pct(ab.get('f1'))} | {_pct(rt['exact_set_accuracy']) if rt else '–'} "
            f"| {_pct(s['citation_precision_mean'])} |"
        )

    lines += [
        "",
        "## Cost and latency",
        "",
        "| Arm | Calls/q | Tokens in/q | Tokens out/q | Notional $ | $ per correct "
        "| Latency p50 (ms) | p95 (ms) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm, s in arms.items():
        sm = s["system"]
        if sm is None:
            lines.append(f"| {arm} | – | – | – | – | – | – | – |")
            continue
        lines.append(
            f"| {arm} | {_num(sm['mean_llm_calls'], '.2f')} | {_num(sm['mean_tokens_in'], '.0f')} "
            f"| {_num(sm['mean_tokens_out'], '.0f')} | {_num(sm['total_notional_usd'], '.4f')} "
            f"| {_num(sm['cost_per_correct_usd'], '.4f')} "
            f"| {_num(sm['latency_total_p50'], '.0f')} | {_num(sm['latency_total_p95'], '.0f')} |"
        )
    return "\n".join(lines) + "\n"


def write_summary(summary: Mapping[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out_dir / "summary.json", out_dir / "summary.md"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(to_markdown(summary), encoding="utf-8")
    return json_path, md_path
