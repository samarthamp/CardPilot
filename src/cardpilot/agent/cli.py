"""`cardpilot ask`: answer one question with one arm (manual checks; LIVE unless cached)."""

from __future__ import annotations

import json
import time
from typing import Any

import typer
from rich.console import Console
from rich.markup import escape

console = Console()


def _trace_line(event: dict[str, Any]) -> str:
    step = event.get("step", "?")
    if step == "redact":
        counts = event.get("redactions") or {}
        return f"redact: {counts or 'nothing'}"
    if step == "vector_search":
        hits = ", ".join(f"{h['id']} ({h['score']})" for h in event.get("hits", []))
        timing = (
            f"encode {event['encode_ms']} ms, search {event['search_ms']} ms, "
            f"rerank {event['rerank_ms']} ms"
        )
        return f"vector_search [{event.get('config')}]: {timing}\n    hits: {hits or 'none'}"
    if step in ("sql", "vector_search") and event.get("status") == "unavailable":
        return f"{step}: unavailable ({event.get('reason')})"
    if step == "sql":
        stages = " -> ".join(a["stage"] for a in event.get("attempts", []))
        line = (
            f"sql: attempts {stages or 'none'}, rows {event.get('row_count')}, "
            f"calls {event.get('llm_calls')} (cache hits {event.get('cache_hits')}), "
            f"exec {event.get('exec_ms')} ms"
        )
        if event.get("sql"):
            line += f"\n    {event['sql']}"
        if event.get("error"):
            line += f"\n    error: {event['error']}"
        return line
    if step == "route":
        line = (
            f"route [{event.get('router')}]: stores {event.get('stores')}"
            f"{' OUT OF SCOPE' if event.get('out_of_scope') else ''}, ranking "
            f"{event.get('ranking')}"
        )
        if event.get("llm_calls"):
            line += f", cache hit {event.get('cache_hit')}, {event.get('ms')} ms"
        if event.get("sub_questions"):
            line += f"\n    sub-questions: {event['sub_questions']}"
        if event.get("scores"):
            line += f"\n    scores: {event['scores']}"
        if event.get("rationale"):
            line += f"\n    why: {event['rationale']}"
        return line
    if step == "graph":
        if event.get("status") == "unavailable":
            return f"graph: unavailable ({event.get('reason')})"
        what = (
            f"template {event.get('template_id')} {json.dumps(event.get('params'), sort_keys=True)}"
            if event.get("path") == "template"
            else f"{event.get('path')}"
        )
        line = (
            f"graph [{event.get('mode')}] {event.get('status')}: {what}, attempts "
            f"{' -> '.join(event.get('attempts', [])) or 'none'}, rows {event.get('row_count')}, "
            f"calls {event.get('llm_calls')} (cache hits {event.get('cache_hits')}), "
            f"db {event.get('db_ms')} ms"
        )
        if event.get("cypher"):
            line += f"\n    {event['cypher']}"
        if event.get("error"):
            line += f"\n    error: {event['error']}"
        if event.get("query") and event.get("reason") == "relax":
            line += "\n    (retry with the full question)"
        return line
    if step == "grade":
        retry = ", ".join(f"{r['store']} ({r['reason']})" for r in event.get("retry", []))
        statuses = event.get("statuses")
        return f"grade (attempt {event.get('attempt')}): {statuses}; retry: {retry or 'none'}"
    if step == "synthesis":
        if event.get("skipped"):
            return f"synthesis: skipped ({event['skipped']})"
        tokens = event.get("tokens", {})
        line = (
            f"synthesis [{event.get('prompt')}, {event.get('model')}]: "
            f"cache hit {event.get('cache_hit')}, {event.get('blocks')} blocks, tokens {tokens}, "
            f"{event.get('ms')} ms"
        )
        if event.get("notes"):
            line += f"\n    notes: {'; '.join(event['notes'])}"
        return line
    if step == "citations":
        line = f"citations: kept {len(event.get('kept', []))}"
        if event.get("mapped"):
            line += f", mapped {event['mapped']}"
        if event.get("dropped"):
            line += f", dropped {event['dropped']}"
        return line
    if step == "abstain":
        return f"abstain: {event.get('reason')}"
    if step == "agent_decide":
        args = json.dumps(event.get("args") or {}, ensure_ascii=False)
        how = "forced (step limit)" if event.get("forced") else f"{event.get('ms')} ms"
        if event.get("retried"):
            how += ", corrective retry"
        line = f"A9 step {event.get('n')}: {event.get('action')} {args} [{how}]"
        if event.get("thought"):
            line += f"\n    thought: {event['thought']}"
        if event.get("error"):
            line += f"\n    error: {event['error']}"
        if event.get("notes"):
            line += f"\n    notes: {'; '.join(event['notes'])}"
        return line
    if step == "agent_duplicate":
        return f"A9 step {event.get('n')}: identical to step {event.get('duplicate_of')}; not rerun"
    return json.dumps(event, default=str)


def ask(
    question: str = typer.Argument(..., help="The question, in the user's words."),
    arm: str = typer.Option(
        "A1",
        "--arm",
        "-a",
        help="Experiment arm: A1 vector, A2 graph, A3 SQL, A4 all stores, A5 LLM router, "
        "A6 learned router, A7 keyword router, A8 oracle router, A9 ReAct agent.",
    ),
    user: str | None = typer.Option(
        None, "--user", "-u", help="Cardholder, e.g. u0001 (SQL in A3-A9)."
    ),
    golden: str | None = typer.Option(
        None, "--golden", help="A8: golden JSONL holding the question's gold stores."
    ),
    max_steps: int | None = typer.Option(
        None, "--max-steps", help="A9: decide steps (default arms.a9.max_steps)."
    ),
    as_json: bool = typer.Option(False, "--json", help="Print the full PipelineResult as JSON."),
) -> None:
    """LIVE (unless cached): answer one question with one arm and show its cost and trace."""
    from cardpilot.agent.pipeline import Pipeline
    from cardpilot.agent.pipelines import build_pipeline
    from cardpilot.config import get_settings
    from cardpilot.llm.client import LLMClient

    settings = get_settings()
    client = LLMClient(settings.llm, run_id=f"ask-{arm.lower()}-{time.strftime('%Y%m%d-%H%M%S')}")
    overrides: dict[str, Any] = {}
    if golden is not None:
        if arm.strip().upper() != "A8":
            raise typer.BadParameter("--golden applies to A8 only", param_hint="--golden")
        overrides["golden"] = golden
    if max_steps is not None:
        if arm.strip().upper() != "A9":
            raise typer.BadParameter("--max-steps applies to A9 only", param_hint="--max-steps")
        overrides["max_steps"] = max_steps
    try:
        if arm.strip().upper() == "A9":
            from cardpilot.agent.pipelines import make_a9

            pipeline: Pipeline = make_a9(client=client, settings=settings, **overrides)
        else:
            pipeline = build_pipeline(arm, client, settings, **overrides)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--arm") from exc
    result = pipeline.run(question, user_id=user)

    if as_json:
        console.print_json(json.dumps(result.model_dump(mode="json", by_alias=True)))
        return

    answer = result.answer
    status = "[yellow]abstained[/]" if answer.abstained else "[green]answered[/]"
    route = f" route {result.route}" if result.route is not None else ""
    console.print(f"[bold]{pipeline.arm}[/] {status}{route}")
    console.print(f"[bold]Answer:[/] {escape(answer.answer)}")
    console.print(f"[bold]Value:[/] {escape(json.dumps(answer.value, ensure_ascii=False))}")
    console.print(f"[bold]Citations:[/] {escape(', '.join(answer.citations) or '(none)')}")
    tokens = result.tokens
    latency = result.latency_ms
    console.print(
        f"llm calls {result.llm_calls}, tokens in {tokens.in_} / cache read {tokens.cache_read} / "
        f"cache write {tokens.cache_write} / out {tokens.out}, notional ${result.notional_usd:.4f}"
    )
    console.print(
        f"latency: retrieval {latency.retrieval:.0f} ms, llm {latency.llm:.0f} ms, "
        f"total {latency.total:.0f} ms"
    )
    console.print("[bold]Trace:[/]")
    for event in result.trace:
        console.print("  " + escape(_trace_line(event)))
