"""`cardpilot audit ...`: run the statement audit and score it against the injected anomalies."""

from __future__ import annotations

from pathlib import Path

import duckdb
import typer
from rich.console import Console
from rich.table import Table

from cardpilot.audit.engine import LABELS, RESULTS_DIR, TABLE, WAREHOUSE, audit_warehouse
from cardpilot.audit.evaluate import evaluate, load_findings, load_labels, save_report
from cardpilot.catalog.build import CARDS_YAML

app = typer.Typer(
    help="Statement audit (hidden charges): run the rules, evaluate against labels.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def run(
    warehouse: Path = typer.Option(WAREHOUSE, help="Warehouse DuckDB file (written in place)."),
    catalog: Path = typer.Option(CARDS_YAML, help="Card catalog (cards.yaml)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Report only; don't write the table."),
    out: Path = typer.Option(RESULTS_DIR / "audit_run.json", help="Run summary (JSON)."),
) -> None:
    """Audit every statement and replace the warehouse's audit_findings table.

    `cardpilot data synth` recreates the warehouse (dropping audit_findings), so run this after it.
    """
    if not warehouse.exists():
        raise typer.BadParameter(f"{warehouse} not found: run `cardpilot data synth` first")
    result = audit_warehouse(warehouse, catalog, write=not dry_run)
    summary = result.summary()
    table = Table(title=f"Audit: {summary['findings']} findings in {summary['runtime_s']} s")
    for column in ("rule", "checked", "findings", "skipped"):
        table.add_column(column, overflow="fold")
    for name, row in summary["per_rule"].items():
        skipped = ", ".join(f"{k}: {v}" for k, v in row["skipped"].items()) or "-"
        table.add_row(name, str(row["checked"]), str(row["findings"]), skipped)
    console.print(table)
    cov = summary["coverage"]
    console.print(
        f"Coverage: {cov['checkable']}/{cov['card_rule_pairs']} card × rule pairs checkable "
        f"({cov['relying_on_unverified_facts']} rely on unverified catalog facts)."
    )
    for row in cov["not_checkable"]:
        console.print(f"  not checkable: {row['card_id']} × {row['anomaly_type']}: {row['reason']}")
    save_report(summary, out)
    where = "not written (dry run)" if dry_run else f"written to {warehouse.name}:{TABLE}"
    console.print(f"Findings {where}. Summary: {out}")


@app.command("eval")
def eval_(
    warehouse: Path = typer.Option(WAREHOUSE, help="Warehouse with an audit_findings table."),
    labels: Path = typer.Option(LABELS, help="labels.duckdb (evaluation only)."),
    catalog: Path = typer.Option(CARDS_YAML, help="Card catalog, to explain misses."),
    out: Path = typer.Option(RESULTS_DIR / "audit_eval.json", help="Report (JSON)."),
) -> None:
    """Precision, recall and F1 per anomaly type against labels.duckdb's injected_anomalies."""
    with duckdb.connect(str(warehouse), read_only=True) as con:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if TABLE not in tables:
            raise typer.BadParameter(f"{warehouse} has no {TABLE}: run `cardpilot audit run` first")
        findings = load_findings(con)
    fresh = audit_warehouse(warehouse, catalog, write=False)
    stale = [(f.statement_id, f.line_id, f.anomaly_type) for f in fresh.findings] != [
        (f.statement_id, f.line_id, f.anomaly_type) for f in findings
    ]
    if stale:
        console.print(
            f"[yellow]warning:[/] {TABLE} differs from a fresh run; re-run `cardpilot audit run`."
        )
    report = evaluate(findings, load_labels(labels), fresh.results)
    report["stale_findings_table"] = stale

    table = Table(title="Audit vs injected anomalies")
    for column in ("type", "labels", "findings", "TP", "FP", "FN", "P", "R", "F1", "line"):
        table.add_column(column, justify="right" if column != "type" else "left")
    rows = {**report["per_type"], "overall": report["overall"]}
    for name, m in rows.items():
        line = "-" if m["line_agreement"] is None else f"{m['line_agreement']:.2f}"
        table.add_row(
            name,
            *(str(m[k]) for k in ("labels", "findings", "tp", "fp", "fn")),
            *(f"{m[k]:.3f}" for k in ("precision", "recall", "f1")),
            line,
        )
    console.print(table)
    for kind in ("false_positives", "false_negatives"):
        for item in report[kind]:
            console.print(
                f"[dim]{kind[:-1].replace('_', ' ')}[/] {item['statement_id']} "
                f"{item['line_id']} {item['anomaly_type']}: {item['reason'][:240]}"
            )
    console.print(
        f"Findings on clean statements: {report['overall']['findings_on_clean_statements']}"
    )
    save_report(report, out)
    console.print(f"Report: {out}")
