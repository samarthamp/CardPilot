"""Run every rule over the warehouse and write ``audit_findings`` into it.

``cardpilot data synth`` recreates ``warehouse.duckdb`` from scratch, which drops this table, so
``cardpilot audit run`` (``make audit``) must run after every synth.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import duckdb

from cardpilot.audit.facts import CardFacts, coverage, load_card_facts
from cardpilot.audit.model import ANOMALY_TYPES, Finding, RuleResult
from cardpilot.audit.rules import RULES
from cardpilot.catalog.build import CARDS_YAML, load_catalog
from cardpilot.config import REPO_ROOT
from cardpilot.paths import PROCESSED_DIR

WAREHOUSE = PROCESSED_DIR / "warehouse.duckdb"
LABELS = PROCESSED_DIR / "labels.duckdb"
RESULTS_DIR = REPO_ROOT / "evals" / "results" / "audit"
TABLE = "audit_findings"

FINDINGS_DDL = f"""
CREATE OR REPLACE TABLE {TABLE} (
    finding_id        VARCHAR PRIMARY KEY,
    statement_id      VARCHAR NOT NULL,
    line_id           VARCHAR NOT NULL,
    user_card_id      VARCHAR NOT NULL,
    card_id           VARCHAR NOT NULL,
    anomaly_type      VARCHAR NOT NULL,
    charged_inr       DECIMAL(12,2) NOT NULL,
    expected_inr      DECIMAL(12,2) NOT NULL,
    difference_inr    DECIMAL(12,2) NOT NULL,
    rule_id           VARCHAR NOT NULL,
    clause_id         VARCHAR,
    explanation       VARCHAR NOT NULL,
    evidence_line_ids VARCHAR NOT NULL
)
"""


@dataclass
class AuditRun:
    findings: list[Finding]
    results: dict[str, RuleResult]
    coverage: list[dict[str, Any]]
    runtime_s: float

    def summary(self) -> dict[str, Any]:
        per_rule = {}
        for anomaly_type, result in self.results.items():
            per_rule[anomaly_type] = {
                "checked": result.checked,
                "findings": len(result.findings),
                "skipped": dict(sorted(Counter(s.kind for s in result.skipped).items())),
            }
        not_checkable = [
            {k: row[k] for k in ("card_id", "anomaly_type", "reason")}
            for row in self.coverage
            if not row["checkable"]
        ]
        checkable = sum(row["checkable"] for row in self.coverage)
        return {
            "findings": len(self.findings),
            "per_rule": per_rule,
            "coverage": {
                "card_rule_pairs": len(self.coverage),
                "checkable": checkable,
                "checkable_share": round(checkable / len(self.coverage), 4)
                if self.coverage
                else 0.0,
                "relying_on_unverified_facts": sum(
                    1
                    for row in self.coverage
                    if row["checkable"] and row["rule_id"] != "generic" and not row["fact_verified"]
                ),
                "not_checkable": not_checkable,
            },
            "runtime_s": round(self.runtime_s, 2),
        }


def run_audit(
    con: duckdb.DuckDBPyConnection,
    facts: Mapping[str, CardFacts],
    rules: Sequence[str] = ANOMALY_TYPES,
) -> AuditRun:
    """Run the rules; findings come back sorted and numbered ``af000001``, ``af000002``, ..."""
    start = time.perf_counter()
    results = {name: RULES[name](con, facts) for name in rules}
    findings = sorted(
        (f for r in results.values() for f in r.findings),
        key=lambda f: (f.statement_id, f.line_id, f.anomaly_type),
    )
    numbered = [replace(f, finding_id=f"af{i:06d}") for i, f in enumerate(findings, start=1)]
    return AuditRun(numbered, results, coverage(facts), time.perf_counter() - start)


def write_findings(con: duckdb.DuckDBPyConnection, findings: Sequence[Finding]) -> None:
    """Replace ``audit_findings`` in the warehouse with these findings."""
    owners = dict(
        con.execute(
            "SELECT s.statement_id, s.user_card_id || '|' || uc.card_id "
            "FROM statements s JOIN user_cards uc USING (user_card_id)"
        ).fetchall()
    )
    rows = []
    for f in findings:
        user_card_id, card_id = str(owners[f.statement_id]).split("|", 1)
        rows.append(
            (
                f.finding_id,
                f.statement_id,
                f.line_id,
                user_card_id,
                card_id,
                f.anomaly_type,
                f.charged_inr,
                f.expected_inr,
                f.difference_inr,
                f.rule_id,
                f.clause_id,
                f.explanation,
                ",".join(f.evidence_line_ids),
            )
        )
    con.execute("BEGIN TRANSACTION")
    try:
        con.execute(FINDINGS_DDL)
        if rows:
            con.executemany(
                f"INSERT INTO {TABLE} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
            )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise


def audit_warehouse(
    warehouse: Path = WAREHOUSE, catalog: Path = CARDS_YAML, *, write: bool = True
) -> AuditRun:
    facts = load_card_facts(load_catalog(catalog))
    with duckdb.connect(str(warehouse), read_only=not write) as con:
        run = run_audit(con, facts)
        if write:
            write_findings(con, run.findings)
    return run
