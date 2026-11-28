"""E2-lite (RQ3): routing accuracy of the cheap routers against the LLM router, on golden set v1.

The learned router (A6) and the keyword-rules router (A7) make no LLM call, so they are scored by
routing every v1 question directly: no pipeline runs. The LLM router's (A5) routes come from an
experiment's result records (E1). The oracle (A8) routes by the gold stores, so it is the ceiling
by construction. Gold route = ``gold.stores`` (empty = out of scope, T6); a router's route is its
stores, or empty when it calls the question out of scope.

``cardpilot eval routing [--exp e1]`` writes ``evals/results/e2_routing/summary.{json,md}``.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from cardpilot.evaluation.metrics import routing_scores
from cardpilot.evaluation.schema import GoldenItem


class RouterLike(Protocol):
    def route(self, question: str, *, user_id: str | None = None) -> Any: ...


def _stores(decision: Any) -> list[str]:
    return [] if getattr(decision, "out_of_scope", False) else list(decision.stores)


def _block(predicted: Sequence[list[str]], gold: Sequence[list[str]]) -> dict[str, Any]:
    scores = routing_scores(predicted, gold)
    return {
        "n": scores.n,
        "exact": round(scores.exact_set_accuracy, 4),
        "per_store": {
            s: {"precision": v.precision, "recall": v.recall, "f1": v.f1}
            for s, v in scores.per_store.items()
        },
    }


def evaluate(
    items: Sequence[GoldenItem],
    routers: Mapping[str, RouterLike],
    recorded: Mapping[str, Mapping[str, list[str]]] | None = None,
) -> dict[str, Any]:
    """Exact-set routing accuracy (overall and per type) and per-store P/R/F1 for every router.
    ``recorded`` maps an arm name to {qid: route} taken from result records."""
    gold: list[list[str]] = [[str(s) for s in i.gold.stores] for i in items]
    predictions: dict[str, list[list[str]]] = {}
    for name, router in routers.items():
        predictions[name] = [
            _stores(router.route(i.question, user_id=(i.meta.get("user_id") or None)))
            for i in items
        ]
    for name, routes in (recorded or {}).items():
        missing = [i.qid for i in items if i.qid not in routes]
        if missing:
            raise ValueError(
                f"{name}: no recorded route for {len(missing)} item(s), e.g. {missing[:3]}"
            )
        predictions[name] = [list(routes[i.qid]) for i in items]
    report: dict[str, Any] = {}
    for name, predicted in predictions.items():
        by_type: dict[str, tuple[list[list[str]], list[list[str]]]] = defaultdict(lambda: ([], []))
        for item, p, g in zip(items, predicted, gold, strict=True):
            by_type[item.type][0].append(p)
            by_type[item.type][1].append(g)
        report[name] = {
            "overall": _block(predicted, gold),
            "by_type": {t: _block(p, g)["exact"] for t, (p, g) in sorted(by_type.items())},
        }
    return report


def routes_from_records(raw_dir: Path, arm: str) -> dict[str, list[str]]:
    from cardpilot.evaluation.schema import load_results

    routes: dict[str, list[str]] = {}
    path = raw_dir / f"{arm}.jsonl"  # one results file per arm (runs.jsonl is run metadata)
    for record in load_results(path):
        if record.arm == arm and record.route is not None:
            routes[record.qid] = list(record.route)
    return routes


def to_markdown(report: Mapping[str, Any], golden: str) -> str:
    types = sorted({t for r in report.values() for t in r["by_type"]})
    lines = [
        "# E2-lite: routing accuracy on golden set v1",
        "",
        f"Golden set: `{golden}`. Exact = the chosen store set equals the gold stores (empty = "
        "out of scope). A6/A7 routed every question directly (0 LLM calls); A5 from recorded "
        "runs (1 LLM call per question).",
        "",
        "| Router | n | Exact | " + " | ".join(types) + " | vector F1 | graph F1 | sql F1 |",
        "|---|---|---|" + "---|" * len(types) + "---|---|---|",
    ]
    for name, r in report.items():
        o = r["overall"]

        def f1(store: str, o: Mapping[str, Any] = o) -> str:
            value = o["per_store"][store]["f1"]
            return "–" if value is None else f"{value:.2f}"

        cells = " | ".join(f"{r['by_type'].get(t, 0):.2f}" for t in types)
        lines.append(
            f"| {name} | {o['n']} | {o['exact']:.3f} | {cells} | {f1('vector')} | {f1('graph')} "
            f"| {f1('sql')} |"
        )
    return "\n".join(lines) + "\n"


def write(report: Mapping[str, Any], out_dir: Path, golden: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(report, indent=1) + "\n")
    (out_dir / "summary.md").write_text(to_markdown(report, golden))


__all__ = ["RouterLike", "evaluate", "routes_from_records", "to_markdown", "write"]
