"""`cardpilot golden ...`: draft the golden-set types and remap their evidence.

T1/T4 are LLM-drafted from the corpus; T2/T3/T5/T6 are templated, with gold computed by code
(T2 from the verified catalog, T3 by hand-written SQL on the warehouse, T5 from the warehouse, the
catalog and the eval-only injected-anomaly labels) and only the question wording paraphrased.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from cardpilot.config import get_settings, resolve_path
from cardpilot.evaluation.golden.corpus import Corpus
from cardpilot.evaluation.golden.draft import DraftResult, write_draft
from cardpilot.evaluation.golden.llm import CallStats
from cardpilot.evaluation.golden.remap import remap_draft
from cardpilot.evaluation.golden.report import record_build
from cardpilot.evaluation.golden.t1 import build_t1, dump_groups, stratification
from cardpilot.evaluation.golden.t4 import build_t4
from cardpilot.evaluation.golden.t6 import build_t6, template_counts
from cardpilot.evaluation.golden.templated import Kit, family_report
from cardpilot.evaluation.schema import GoldenItem
from cardpilot.llm.client import LLMClient, QuotaPausedError

app = typer.Typer(help="Golden set: draft T1-T6 items and remap evidence.", no_args_is_help=True)
TYPES = ("T1", "T2", "T3", "T4", "T5", "T6")
TEMPLATED = ("T2", "T3", "T5")
console = Console()

DRAFT_DIR = Path("evals/golden/v1/draft")
GOLDEN_TIMEOUT_S = 1500  # Opus at high effort writes 10-15 items per call


def _client(qtype: str) -> LLMClient:
    settings = get_settings().llm
    settings = settings.model_copy(
        update={
            "timeout_s": max(settings.timeout_s, GOLDEN_TIMEOUT_S),
            "max_concurrency": min(settings.max_concurrency, 2),
        }
    )
    client = LLMClient(settings, run_id=f"golden-{qtype.lower()}-{time.strftime('%Y%m%d-%H%M%S')}")
    console.print(f"Claude Code CLI [bold]{client.cli_version}[/] · ledger {client.ledger.path}")
    return client


@app.command()
def draft(
    qtype: str = typer.Option(..., "--type", "-t", help="T1, T2, T3, T4, T5 or T6."),
    out_dir: Path = typer.Option(DRAFT_DIR, help="Output directory."),
    plan: bool = typer.Option(
        False,
        help="Print the plan and exit, no LLM (T1: candidate chunks; T2/T3/T5: every templated "
        "question with its computed gold).",
    ),
    critic: bool = typer.Option(True, help="T2/T3/T5: run the critic after paraphrasing."),
    graph_check: bool = typer.Option(
        True, help="T2: compare the gold with the matching graph templates (needs Neo4j)."
    ),
) -> None:
    """LIVE: draft one question type (generator/paraphraser + critic), write kept and rejected."""
    qtype = qtype.upper()
    if qtype not in TYPES:
        raise typer.BadParameter("--type must be one of " + ", ".join(TYPES))
    corpus = Corpus.load()
    if qtype in TEMPLATED:
        _draft_templated(qtype, corpus, out_dir, plan=plan, critic=critic, graph_check=graph_check)
        return
    if plan:
        console.print(dump_groups(corpus))
        return
    client = _client(qtype)
    stats = CallStats()
    extra: dict[str, object] = {}
    result: DraftResult
    try:
        if qtype == "T1":
            result = build_t1(client, corpus, stats)
            extra["kept_by_group"] = stratification(result.kept)
            extra["drafted_by_group"] = stratification([*result.kept, *result.rejected])
        elif qtype == "T4":
            path = resolve_path(get_settings().kg.extraction_dir) / "extractions.jsonl"
            result, skipped, kinds = build_t4(client, corpus, path, stats)
            extra.update(
                seeds_by_kind=kinds,
                skipped_seeds=skipped,
                correspondences_used=bool(kinds.get("b")),
                kept_by_kind=_count(result.kept, "seed_kind"),
            )
        else:
            result = build_t6(client, corpus, stats)
            extra["kept_by_template"] = template_counts(result.kept)
    except QuotaPausedError as exc:
        console.print(f"[yellow]Paused: {exc}. Re-run the same command to resume from cache.[/]")
        raise typer.Exit(2) from exc
    out = resolve_path(out_dir)
    kept_path, rejected_path = write_draft(result, out)
    extra["failed_batches"] = stats.failed
    entry = record_build(
        out, result, run_id=client.ledger.run_id, ledger=client.ledger.path, extra=extra
    )
    table = Table(title=f"{qtype} draft")
    for col in ("drafted", "kept", "rejected", "live calls", "notional $"):
        table.add_column(col)
    table.add_row(
        str(entry["drafted"]),
        str(entry["kept"]),
        str(entry["rejected"]),
        str(entry["ledger"]["live_calls"]),
        f"{entry['ledger']['notional_usd']:.2f}",
    )
    console.print(table)
    console.print(f"reject reasons: {entry['reject_reasons']}")
    for key, value in extra.items():
        console.print(f"{key}: {value}")
    if result.problems:
        console.print(f"[red]check_golden_set problems: {result.problems}[/]")
    console.print(f"wrote {kept_path} and {rejected_path}")


def _draft_templated(
    qtype: str, corpus: Corpus, out_dir: Path, *, plan: bool, critic: bool, graph_check: bool
) -> None:
    from cardpilot.evaluation.golden import t2, t3, t5

    module = {"T2": t2, "T3": t3, "T5": t5}[qtype]
    kit = Kit.load(corpus)
    out = resolve_path(out_dir)
    if plan:
        for c in module.make_candidates(kit):
            console.print(f"[bold]{c.local_id}[/] {c.template_id} {c.meta.get('user_id', '')}")
            console.print(f"  {c.question}")
            console.print(f"  gold ({c.value_type}): {c.value!r}")
            console.print(f"  {c.answer}")
            console.print(f"  evidence: {', '.join(c.evidence_ids)}")
        return
    builder = {"T2": t2.build_t2, "T3": t3.build_t3, "T5": t5.build_t5}[qtype]
    client = _client(qtype)
    stats = CallStats()
    try:
        result = builder(client, kit, stats, draft_dir=out, critic=critic)
    except QuotaPausedError as exc:
        console.print(f"[yellow]Paused: {exc}. Re-run the same command to resume from cache.[/]")
        raise typer.Exit(2) from exc
    extra: dict[str, object] = {
        "families": family_report(module.FAMILIES),
        "v1_templates": sorted(
            {i.template_id for i in [*result.kept, *result.rejected] if i.template_id}
        ),
        "kept_by_template": template_counts(result.kept),
        "kept_by_family": _count(result.kept, "family"),
        "failed_batches": stats.failed,
        "paraphrase_fallbacks": sum(
            "paraphrase_fallback" in i.meta.get("flags", [])
            for i in [*result.kept, *result.rejected]
        ),
        "critic": critic,
    }
    if qtype in ("T3", "T5"):
        extra["users"] = len({i.meta.get("user_id") for i in result.kept})
    if qtype == "T5":
        extra["kept_by_value"] = _count_value(result.kept)
    if qtype == "T2" and graph_check:
        extra["graph_check"] = _graph_check(result.kept)
    kit.close()
    kept_path, rejected_path = write_draft(result, out)
    entry = record_build(
        out, result, run_id=client.ledger.run_id, ledger=client.ledger.path, extra=extra
    )
    table = Table(title=f"{qtype} draft")
    for col in ("drafted", "kept", "rejected", "live calls", "notional $"):
        table.add_column(col)
    table.add_row(
        str(entry["drafted"]),
        str(entry["kept"]),
        str(entry["rejected"]),
        str(entry["ledger"]["live_calls"]),
        f"{entry['ledger']['notional_usd']:.2f}",
    )
    console.print(table)
    console.print(f"reject reasons: {entry['reject_reasons']}")
    for key in ("kept_by_family", "paraphrase_fallbacks", "users", "kept_by_value", "graph_check"):
        if key in extra:
            console.print(f"{key}: {extra[key]}")
    if result.problems:
        console.print(f"[red]check_golden_set problems: {result.problems}[/]")
    console.print(f"wrote {kept_path} and {rejected_path}")


def _count_value(items: Sequence[GoldenItem]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        key = (
            f"{item.meta.get('family')}={item.gold.value}"
            if item.gold.value_type == "bool"
            else str(item.meta.get("family"))
        )
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _graph_check(items: Sequence[GoldenItem]) -> dict[str, object]:
    """Run the matching graph template of each T2 item and report every disagreement."""
    from cardpilot.evaluation.golden.t2 import graph_consistency
    from cardpilot.stores.neo4j import get_driver, run_read

    try:
        driver = get_driver()
        rows = graph_consistency(items, lambda cypher, params: run_read(driver, cypher, params))
        driver.close()
    except Exception as exc:  # Neo4j down: say so, do not fail the draft
        console.print(f"[yellow]graph check skipped: {exc}[/]")
        return {"skipped": str(exc)[:200]}
    disagreements = [r for r in rows if not r["agree"]]
    for r in disagreements:
        console.print(f"[red]graph disagreement[/] {r}")
    return {
        "checked": len(rows),
        "agree": len(rows) - len(disagreements),
        "no_template": len(items) - len(rows),
        "disagreements": disagreements,
    }


def _count(items: Sequence[GoldenItem], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        value = str(item.meta.get(key, "?"))
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


@app.command()
def remap(
    out_dir: Path = typer.Option(DRAFT_DIR, help="Draft directory."),
    dry_run: bool = typer.Option(False, help="Report only; do not rewrite the files."),
) -> None:
    """Recompute T1/T4 chunk evidence ids from the verbatim quotes against the current chunks."""
    corpus = Corpus.load()
    reports = remap_draft(resolve_path(out_dir), corpus, write=not dry_run)
    for name, report in reports.items():
        console.print(f"{name}: {report.items} items, {report.changed} with new chunk ids")
        for issue in report.issues:
            console.print(
                f"  [yellow]{issue['qid']}[/] {issue['status']}: {issue['chunk_ids']} "
                f"({issue['quote']!r})"
            )
    if dry_run:
        console.print("dry run: nothing written")
    raise typer.Exit(
        1 if any(i["status"] == "missing" for r in reports.values() for i in r.issues) else 0
    )


V1_DIR = Path("evals/golden/v1")


@app.command("router-train")
def router_train(
    out_dir: Path = typer.Option(V1_DIR, help="Where router_train.jsonl and dev.jsonl go."),
    draft_dir: Path = typer.Option(DRAFT_DIR, help="Golden set v1 drafts (kept and rejected)."),
    plan: bool = typer.Option(False, help="Print the candidate pools and exit, no LLM."),
) -> None:
    """LIVE: build the router-train split (~800) and the dev set (~30), disjoint from v1."""
    import json

    from cardpilot.evaluation.golden import router_train as rt

    corpus = Corpus.load()
    kit = Kit.load(corpus)
    the_plan = rt.make_plan(kit, resolve_path(draft_dir))
    summary = rt.plan_summary(the_plan)
    if plan:
        console.print_json(json.dumps(summary, ensure_ascii=False))
        kit.close()
        return
    client = _client("rt")
    stats = CallStats()
    try:
        result = rt.build(client, kit, the_plan, stats)
    except QuotaPausedError as exc:
        console.print(f"[yellow]Paused: {exc}. Re-run the same command to resume from cache.[/]")
        raise typer.Exit(2) from exc
    finally:
        kit.close()
    out = resolve_path(out_dir)
    entry = rt.write_split(
        out, result, the_plan, run_id=client.ledger.run_id, ledger=client.ledger.path
    )
    console.print_json(json.dumps(entry["router_train"]["counts"], ensure_ascii=False))
    console.print_json(json.dumps(entry["dev"]["counts"], ensure_ascii=False))
    console.print(f"overlap: {entry['overlap_counts']}")
    console.print(f"live calls {entry['ledger']['live_calls']}, failed batches {stats.failed}")
    bad = {k: v for k, v in entry["overlap_counts"].items() if any(v.values())}
    if bad:
        console.print(f"[red]overlap is not zero: {bad}[/]")
        raise typer.Exit(1)


@app.command()
def overlap(
    files: list[Path] = typer.Argument(
        None, help="Golden files to check (default: router_train.jsonl and dev.jsonl)."
    ),
    draft_dir: Path = typer.Option(DRAFT_DIR, help="Golden set v1 drafts (kept and rejected)."),
) -> None:
    """Overlap of each file with golden set v1 and with the other files: shared template ids,
    shared chunk ids, near-duplicate questions (all must be 0). No LLM."""
    from cardpilot.evaluation.golden import router_train as rt
    from cardpilot.evaluation.schema import load_golden

    paths = (
        [resolve_path(p) for p in files]
        if files
        else [
            resolve_path(V1_DIR / rt.ROUTER_TRAIN_FILE),
            resolve_path(V1_DIR / rt.DEV_FILE),
        ]
    )
    v1 = rt.load_v1(resolve_path(draft_dir))
    loaded = {p: load_golden(p) for p in paths}
    nonzero = False
    table = Table(title="overlap (template ids / chunk ids / near-duplicate questions)")
    for col in ("file", "against", "items", "template ids", "chunk ids", "near-dups"):
        table.add_column(col)
    for path, items in loaded.items():
        targets = [("v1 drafts", v1)] + [(o.name, loaded[o]) for o in loaded if o != path]
        for name, against in targets:
            report = rt.overlap(items, against)
            c = rt.overlap_counts(report)
            nonzero |= any(c.values())
            table.add_row(
                path.name,
                name,
                str(len(items)),
                str(c["template_ids"]),
                str(c["chunk_ids"]),
                str(c["near_duplicates"]),
            )
            for key in ("template_ids", "chunk_ids", "near_duplicates"):
                for x in report[key][:10]:
                    console.print(f"  [red]{path.name} vs {name} {key}[/]: {x}")
    console.print(table)
    raise typer.Exit(1 if nonzero else 0)


@app.command()
def freeze(
    dry_run: bool = typer.Option(False, "--dry-run", help="Check and report; write nothing."),
) -> None:
    """Freeze golden set v1: drafts + H2 decisions -> evals/golden/v1/questions.jsonl,
    its sha256, a build-log entry, and golden_sha256 in configs/experiments/e1.yaml."""
    from cardpilot.evaluation.golden.freeze import FreezeError, build_frozen, write_frozen
    from cardpilot.evaluation.golden.review import ReviewIncompleteError

    try:
        items, report = build_frozen()
    except (FreezeError, ReviewIncompleteError) as exc:
        problems = getattr(exc, "problems", [str(exc)])
        console.print(f"[red]Not ready to freeze: {len(problems)} problem(s)[/red]")
        for problem in problems[:25]:
            console.print(f"  - {problem}")
        if len(problems) > 25:
            console.print(f"  ... and {len(problems) - 25} more")
        raise typer.Exit(1) from None
    console.print(
        f"Ready: {report['total']} items {report['counts']}; H2 decisions {report['h2_decisions']}"
    )
    for fix in report["fixes"]:
        console.print(f"  fix {fix['qid']}: {fix['why']}")
    if report["audit_rescues_not_added"]:
        console.print(f"  audit rescues reported, not added: {report['audit_rescues_not_added']}")
    if dry_run:
        console.print("Dry run: nothing written.")
        return
    sha = write_frozen(items, report)
    console.print(
        f"[green]Frozen[/green] evals/golden/v1/questions.jsonl sha256 {sha} (set in e1.yaml)"
    )
