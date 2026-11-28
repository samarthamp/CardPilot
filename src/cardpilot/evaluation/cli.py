"""`cardpilot eval ...`: run (or resume) an experiment, and summarise its results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer
from rich.console import Console

from cardpilot.evaluation import judge as judge_mod
from cardpilot.evaluation.runner import (
    ExperimentConfig,
    RunnerError,
    find_config,
    load_config,
    run_experiment,
)
from cardpilot.evaluation.summarize import summarize as summarize_experiment
from cardpilot.evaluation.summarize import write_summary

app = typer.Typer(
    help="Benchmark experiments: resumable runs over the golden set, and summaries.",
    no_args_is_help=True,
)
console = Console()


def _arm_list(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [a.strip() for a in value.split(",") if a.strip()]


@app.command()
def run(
    experiment: Path = typer.Argument(..., help="Experiment YAML (configs/experiments/*.yaml)."),
    arms: str | None = typer.Option(None, "--arms", help="Comma-separated subset, e.g. A1,A3."),
    limit: int | None = typer.Option(None, "--limit", min=1, help="First N selected questions."),
    retry_errors: bool = typer.Option(
        False, "--retry-errors", help="Also re-run questions whose latest record is an error."
    ),
    allow_unfrozen: bool = typer.Option(
        False, "--allow-unfrozen", help="Run even if the golden file's hash is not the frozen one."
    ),
) -> None:
    """Run every (arm, question) pair not yet done; re-running resumes.

    Exit codes: 0 done (error records possible), 75 paused (usage window; resume later),
    130 interrupted.
    """
    try:
        config = load_config(experiment)
        report = run_experiment(
            config,
            config_path=experiment,
            arms=_arm_list(arms),
            limit=limit,
            retry_errors=retry_errors,
            allow_unfrozen=allow_unfrozen,
        )
    except RunnerError as exc:
        console.print(f"[red]error:[/] {exc}")
        raise typer.Exit(2) from exc
    console.print(
        f"{report.exp}: {report.status}. Wrote {report.ran} records ({report.errors} errors), "
        f"{report.already_done}/{report.planned} were already done, {report.not_run} left; "
        f"notional ${report.notional_usd:.4f}. Results: {report.output_dir}"
    )
    if report.errored_kept and not retry_errors:
        console.print(f"{report.errored_kept} earlier error records kept (--retry-errors).")
    if report.status != "complete":
        console.print(f"Resume with:\n  {report.resume_command}")
    raise typer.Exit(report.exit_code)


@app.command()
def summarize(
    experiment: str = typer.Argument(..., help="Experiment name (or path to its YAML)."),
    policy: str = typer.Option(
        "first", "--policy", help="Judge label per item when replicated: 'first' or 'majority'."
    ),
    no_aliases: bool = typer.Option(
        False,
        "--no-aliases",
        help="Compare card / category answers without the catalog alias map (exact ids only).",
    ),
) -> None:
    """Score every arm and write summary.json and summary.md (default evals/results/<exp>/).

    Card and category answers are compared through the catalog alias map
    (``evaluation/aliases.yaml``), so display names score like their catalog-id gold; turn it off
    with ``--no-aliases``. Items the deterministic scorer can't decide take the LLM judge's
    verdict from ``evals/results/<exp>/judgments.jsonl`` (run ``cardpilot eval judge`` first);
    without it they stay pending.
    """
    try:
        config = load_config(find_config(experiment))
    except RunnerError as exc:
        console.print(f"[red]error:[/] {exc}")
        raise typer.Exit(2) from exc
    judged = judge_mod.load_judged(config, policy=_policy(policy))
    summary = summarize_experiment(config, judged=judged, aliases=None if no_aliases else "catalog")
    if judged:
        console.print(f"Using {len(judged)} judge verdicts (policy: {policy}).")
    json_path, md_path = write_summary(summary, config.results_dir)
    for arm, s in summary["arms"].items():
        acc = s["accuracy"]
        acc_text = (
            "no scored items"
            if acc is None
            else f"{100 * acc['estimate']:.1f}% [{100 * acc['low']:.1f}, {100 * acc['high']:.1f}]"
        )
        console.print(
            f"{arm}: {acc_text} over {s['n_scored']} scored; {s['n_pending']} pending, "
            f"{s['n_errors']} errors, {s['n_missing']} missing"
        )
    console.print(f"Wrote {json_path} and {md_path}")


# ---------------------------------------------------------------------------------------------
# LLM judge and H3 calibration: judge, h3-sample, agreement
# ---------------------------------------------------------------------------------------------


def _load_experiment(experiment: str) -> ExperimentConfig:
    try:
        return load_config(find_config(experiment))
    except RunnerError as exc:
        console.print(f"[red]error:[/] {exc}")
        raise typer.Exit(2) from exc


def _policy(value: str) -> judge_mod.Policy:
    if value == "first":
        return "first"
    if value == "majority":
        return "majority"
    raise typer.BadParameter("--policy must be 'first' or 'majority'")


def _pct_ci(block: dict[str, Any] | None) -> str:
    if not block or block.get("estimate") is None:
        return "n/a"
    low, high = block.get("low"), block.get("high")
    ci = "" if low is None or high is None else f" [{low:.2f}, {high:.2f}]"
    return f"{block['estimate']:.2f}{ci}"


@app.command()
def judge(
    experiment: str = typer.Argument(..., help="Experiment name (or path to its YAML)."),
    all_items: bool = typer.Option(
        False, "--all", help="Judge every answered item, not only the free-text ones (calibration)."
    ),
    replicates: int = typer.Option(
        1, "--replicates", min=1, help="Passes in total; passes 2..K run on --subset (test-retest)."
    ),
    subset: int | None = typer.Option(
        None, "--subset", min=1, help="Items in the replicate passes (stratified); default all."
    ),
    batch_size: int = typer.Option(
        judge_mod.DEFAULT_BATCH_SIZE, "--batch-size", min=1, help="Items per judge call."
    ),
    seed: int = typer.Option(judge_mod.DEFAULT_SEED, "--seed", help="Base shuffle seed."),
    workers: int = typer.Option(
        judge_mod.DEFAULT_WORKERS, "--workers", min=1, max=4, help="Parallel judge calls."
    ),
    arms: str | None = typer.Option(None, "--arms", help="Comma-separated subset, e.g. A1,A3."),
    policy: str = typer.Option(
        "first", "--policy", help="Label per item when replicated: 'first' or 'majority'."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Count items and calls; make no LLM call."
    ),
) -> None:
    """Grade free-text answers with the LLM judge (resumable).

    Writes judgments.jsonl and judge_report.json in evals/results/<exp>/. Exit 75 when paused
    by the usage window (re-run to resume).
    """
    import time

    from cardpilot.config import get_settings
    from cardpilot.llm.client import LLMClient, QuotaPausedError

    config = _load_experiment(experiment)
    chosen = _policy(policy)
    client = LLMClient(get_settings().llm, run_id=f"judge-{time.strftime('%Y%m%d-%H%M%S')}")
    try:
        report = judge_mod.run_judge(
            config,
            client,
            all_items=all_items,
            replicates=replicates,
            subset=subset,
            batch_size=batch_size,
            seed=seed,
            workers=workers,
            arms=_arm_list(arms),
            dry_run=dry_run,
        )
    except QuotaPausedError as exc:
        console.print(f"[yellow]paused:[/] {exc}\nRe-run the same command to resume.")
        raise typer.Exit(75) from exc
    except RunnerError as exc:
        console.print(f"[red]error:[/] {exc}")
        raise typer.Exit(2) from exc
    console.print(f"{report.exp}: judge {report.model} ({report.effort}), {report.prompt_id}")
    for r in report.replicates:
        console.print(
            f"  replicate {r.replicate}: {r.n_items} items, {r.n_done} already judged, "
            f"{r.n_to_judge} to judge in {r.n_batches} batches"
            + ("" if dry_run else f"; judged {r.judged}, failed {r.failed}")
        )
    if dry_run:
        console.print("Dry run: no calls made (retries can add up to 1 call per batch).")
        return
    console.print(f"{report.calls} calls ({report.live_calls} live). Judgments: {report.path}")
    summary = judge_mod.build_report(config, policy=chosen, arms=_arm_list(arms))
    out = judge_mod.write_json(config.results_dir / judge_mod.REPORT_FILE, summary)
    for arm, s in summary["arms"].items():
        js = s["judge_scored"]["overall"]
        acc = "n/a" if js["accuracy"] is None else f"{100 * js['accuracy']:.1f}%"
        pc = "n/a" if js["partial_credit"] is None else f"{js['partial_credit']:.3f}"
        console.print(
            f"  {arm}: judge-scored {js['n']} (c {js['c']} / p {js['p']} / i {js['i']}), "
            f"accuracy {acc}, partial credit {pc}; T5 explanations judged "
            f"{s['t5_explanation']['explanations']['n']}"
        )
    for tr in summary["test_retest"]:
        lab = tr["labels"]
        console.print(
            f"  test-retest r{tr['replicates'][0]} vs r{tr['replicates'][1]} (n={lab['n']}): "
            f"agreement {_pct_ci(lab['percent_agreement'])}, kappa {_pct_ci(lab['kappa'])}"
        )
    if summary["n_stale_judgments"]:
        console.print(
            f"  {summary['n_stale_judgments']} stale judgments ignored (answers changed)."
        )
    console.print(f"Wrote {out}")


@app.command("h3-sample")
def h3_sample(
    experiment: str = typer.Argument(..., help="Experiment name (or path to its YAML)."),
    n: int = typer.Option(judge_mod.H3_SAMPLE_SIZE, "--n", min=1, help="Items to sample."),
    seed: int = typer.Option(judge_mod.DEFAULT_SEED, "--seed", help="Sampling seed."),
    out: Path = typer.Option(judge_mod.QUEUE_FILE, "--out", help="Queue file (JSONL)."),
    fresh: bool = typer.Option(
        False, "--fresh", help="Append a new round of items not already in the queue."
    ),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace an existing queue."),
    arms: str | None = typer.Option(None, "--arms", help="Comma-separated subset, e.g. A1,A3."),
) -> None:
    """Draw the blind, stratified H3 labeling sample and write it as a labeling queue."""
    config = _load_experiment(experiment)
    existing = judge_mod.load_queue(out)
    if existing and not (fresh or overwrite):
        console.print(f"[red]error:[/] {out} exists; use --fresh (new round) or --overwrite.")
        raise typer.Exit(2)
    if overwrite:
        existing = []
    round_ = max((q.round for q in existing if q.exp == config.name), default=0) + 1
    try:
        items = judge_mod.draw_h3_sample(
            config,
            n=n,
            seed=seed,
            round_=round_,
            exclude={q.item_key for q in existing},
            arms=_arm_list(arms),
        )
    except RunnerError as exc:
        console.print(f"[red]error:[/] {exc}")
        raise typer.Exit(2) from exc
    if not items:
        console.print(
            "[red]error:[/] no judge-graded answers to sample (run the experiment first)."
        )
        raise typer.Exit(1)
    judge_mod.write_queue(out, items, append=bool(existing))
    by_type: dict[str, int] = {}
    for q in items:
        by_type[q.type] = by_type.get(q.type, 0) + 1
    console.print(
        f"Wrote {len(items)} items (round {round_}) to {out}; by type: "
        + ", ".join(f"{t} {k}" for t, k in sorted(by_type.items()))
    )


@app.command()
def agreement(
    experiment: str = typer.Argument(..., help="Experiment name (or path to its YAML)."),
    labels: Path = typer.Option(judge_mod.HUMAN_LABELS_FILE, "--labels", help="Human labels."),
    queue: Path = typer.Option(judge_mod.QUEUE_FILE, "--queue", help="The H3 queue file."),
    annotator: str | None = typer.Option(None, "--annotator", help="Whose labels to use."),
    policy: str = typer.Option("first", "--policy", help="'first' or 'majority' judge label."),
    round_: list[int] | None = typer.Option(None, "--round", help="Only these H3 rounds."),
) -> None:
    """Judge-vs-human agreement on the H3 labels (kappa, pi, verdict).

    Cohen's kappa and Scott's pi with bootstrap CIs ('u' excluded) and the accept / caveat /
    revise verdict; writes judge_agreement.json in evals/results/<exp>/.
    """
    config = _load_experiment(experiment)
    try:
        result = judge_mod.compute_agreement(
            config,
            labels_path=labels,
            queue_path=queue,
            annotator=annotator,
            policy=_policy(policy),
            rounds=round_ or None,
        )
    except ValueError as exc:
        console.print(f"[red]error:[/] {exc}")
        raise typer.Exit(2) from exc
    out = judge_mod.write_json(config.results_dir / judge_mod.AGREEMENT_FILE, result)
    console.print(
        f"{config.name}: {result['n_paired']} paired items ({result['n_unsure']} unsure), "
        f"{result['n_without_judgment']} without a judgment, {result['n_stale']} stale"
    )
    if "labels" in result:
        lab = result["labels"]
        console.print(
            f"  n={lab['n']}: agreement {_pct_ci(lab['percent_agreement'])}, "
            f"kappa {_pct_ci(lab['kappa'])}, pi {_pct_ci(lab['pi'])}; "
            f"correct-vs-not kappa {_pct_ci(result['correct_vs_not']['kappa'])}"
        )
    console.print(f"  verdict: {result['verdict']}. Wrote {out}")


# ---------------------------------------------------------------------------------------------
# E0 retrieval ablation: no LLM calls
# ---------------------------------------------------------------------------------------------


@app.command("e0")
def e0_command(
    golden: list[Path] = typer.Option(
        None,
        "--golden",
        help="Golden JSONL file(s); repeat for several. Default: evals/golden/v1/questions.jsonl.",
    ),
    sha256: str | None = typer.Option(
        None, "--sha256", help="Freeze hash the golden items must have (schema.golden_sha256)."
    ),
    allow_unfrozen: bool = typer.Option(
        False, "--allow-unfrozen", help="Run on an unfrozen/draft golden set (a pilot)."
    ),
    types: str = typer.Option("T1,T4", "--types", help="Slices: items of these types."),
    limit: int | None = typer.Option(None, "--limit", min=1, help="First N items per type."),
    strategies: str | None = typer.Option(None, "--strategies", help="structural,fixed"),
    embedders: str | None = typer.Option(None, "--embedders", help="e.g. bge-base,qwen3-0.6b"),
    modes: str | None = typer.Option(None, "--modes", help="bm25,dense,hybrid"),
    rerank: str = typer.Option("both", "--rerank", help="off, on or both"),
    tag: str | None = typer.Option(None, "--tag", help="Output tag (default: derived)."),
    out_dir: Path | None = typer.Option(
        None, "--out-dir", help="Output directory (default evals/results/e0/<tag>)."
    ),
    refresh: bool = typer.Option(False, "--refresh", help="Ignore cached retrievals; recompute."),
    no_cache: bool = typer.Option(False, "--no-cache", help="Neither read nor write the cache."),
    relevance: str = typer.Option(
        "in-force",
        "--relevance",
        help="Which documents may supply the quote: in-force (default), same-source or any.",
    ),
    same_source: bool = typer.Option(
        False, "--same-source", help="Deprecated alias for --relevance same-source."
    ),
) -> None:
    """E0: BM25 / dense / hybrid / +rerank × chunkers × embedders, scored by support-quote
    containment. Makes no LLM calls. Writes results.jsonl, summary.json and summary.md.

    Retrievals are cached (evals/results/e0/cache/retrieval.jsonl); a re-run only computes what is
    missing and loads only the models it needs, one at a time.
    """
    from typing import cast

    from cardpilot.config import get_settings
    from cardpilot.evaluation import e0
    from cardpilot.evaluation.schema import QuestionType
    from cardpilot.ingest.chunk import Strategy
    from cardpilot.retrieval.vector import Mode

    try:
        known_embedders = list(get_settings().retrieval.embedders)
        picked_types = e0.parse_list(types, ["T1", "T2", "T3", "T4", "T5", "T6"], "types")
        picked_strategies = e0.parse_list(strategies, list(e0.STRATEGIES), "strategies")
        picked_embedders = e0.parse_list(embedders, known_embedders, "embedders")
        picked_modes = e0.parse_list(modes, list(e0.MODES), "modes")
        if relevance not in e0.RELEVANCE_MODES:
            raise e0.E0Error(f"--relevance must be one of {list(e0.RELEVANCE_MODES)}")
        picked_relevance = "same-source" if same_source else relevance
        rerank_values = {"off": (False,), "on": (True,), "both": (False, True)}
        if rerank not in rerank_values:
            raise e0.E0Error("--rerank must be off, on or both")
        options = e0.E0Options(
            golden=list(golden) if golden else [e0.DEFAULT_GOLDEN],
            sha256=sha256,
            allow_unfrozen=allow_unfrozen,
            types=cast(tuple[QuestionType, ...], tuple(picked_types or e0.SLICES)),
            limit=limit,
            strategies=cast(tuple[Strategy, ...], tuple(picked_strategies or e0.STRATEGIES)),
            embedders=tuple(picked_embedders or known_embedders),
            modes=cast(tuple[Mode, ...], tuple(picked_modes or e0.MODES)),
            rerank=rerank_values[rerank],
            tag=tag,
            out_dir=out_dir,
            cache_path=None if no_cache else e0.DEFAULT_CACHE,
            refresh=refresh,
            relevance=picked_relevance,
        )
        report = e0.run_e0(options)
    except e0.E0Error as exc:
        console.print(f"[red]error:[/] {exc}")
        raise typer.Exit(2) from exc
    s = report.stats
    label = "PILOT (unfrozen golden set)" if report.pilot else "frozen golden set"
    console.print(
        f"E0 {label}: {report.n_configs} configs over {report.n_items} items; "
        f"{s.searches_run} searches run ({s.searches_cached} cached), "
        f"{s.reranks_run} rerankings run ({s.reranks_cached} cached)."
    )
    for slice_name, block in report.summary["slices"].items():
        best = max(block["configs"].items(), key=lambda kv: kv[1]["ndcg@10"]["estimate"])
        console.print(
            f"  {slice_name}: best nDCG@10 {best[1]['ndcg@10']['estimate']:.3f} ({best[0]}), "
            f"n={block['n']}"
        )
    console.print(f"Wrote {report.output_dir}/{{results.jsonl,summary.json,summary.md}}")


@app.command("routing")
def routing(
    golden: Path = typer.Option(Path("evals/golden/v1/questions.jsonl"), help="Golden JSONL."),
    exp: str = typer.Option("", help="Experiment whose A5 records give the LLM router's routes."),
    out_dir: Path = typer.Option(Path("evals/results/e2_routing"), help="Output directory."),
) -> None:
    """E2-lite (RQ3): routing accuracy of the learned (A6) and rules (A7) routers on v1, with
    the LLM router (A5) from an experiment's records. No LLM calls (loads bge-base for A6)."""
    from cardpilot.agent.pipelines import shared_linker
    from cardpilot.config import get_settings, resolve_path
    from cardpilot.evaluation import routing as routing_mod
    from cardpilot.evaluation.schema import load_golden
    from cardpilot.retrieval.embed import get_embedder
    from cardpilot.router.learned import LearnedRouter
    from cardpilot.router.rules import KeywordRouter

    settings = get_settings()
    items = load_golden(resolve_path(golden))
    routers: dict[str, routing_mod.RouterLike] = {
        "A6 learned": LearnedRouter.load(
            resolve_path(Path(settings.arms.routed.learned_model)),
            get_embedder(settings.arms.a1.vector.embedder),
        ),
        "A7 rules": KeywordRouter(shared_linker(embedding=False), as_of=settings.sql.as_of),
    }
    recorded = {}
    if exp:
        raw = resolve_path(Path("evals/results/raw") / exp)
        recorded["A5 LLM"] = routing_mod.routes_from_records(raw, "A5")
    report = routing_mod.evaluate(items, routers, recorded)
    routing_mod.write(report, resolve_path(out_dir), str(golden))
    for name, r in report.items():
        overall = r["overall"]
        console.print(f"{name}: exact {overall['exact']:.3f} over {overall['n']}; {r['by_type']}")
    console.print(f"Wrote {resolve_path(out_dir)}/summary.json and summary.md")
