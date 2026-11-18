"""Compare the engine's findings with the injected anomalies in ``labels.duckdb``.

This is the only module of the audit package that opens the labels, and it does so after the
findings exist. A finding matches a label when both name the same statement and anomaly type
(at most one label per statement); whether they also name the same line is reported
separately as ``line_agreement``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb

from cardpilot.audit.model import ANOMALY_TYPES, Finding, RuleResult


@dataclass(frozen=True)
class Label:
    anomaly_id: str
    statement_id: str
    line_id: str
    anomaly_type: str
    charged_inr: Decimal
    expected_inr: Decimal
    note: str


def load_labels(path: Path) -> list[Label]:
    with duckdb.connect(str(path), read_only=True) as con:
        rows = con.execute(
            "SELECT anomaly_id, statement_id, line_id, anomaly_type, charged_inr, expected_inr, "
            "coalesce(note, '') FROM injected_anomalies ORDER BY anomaly_id"
        ).fetchall()
    return [Label(r[0], r[1], r[2], r[3], Decimal(r[4]), Decimal(r[5]), r[6]) for r in rows]


def load_findings(con: duckdb.DuckDBPyConnection) -> list[Finding]:
    rows = con.execute(
        "SELECT finding_id, statement_id, line_id, anomaly_type, charged_inr, expected_inr, "
        "rule_id, clause_id, explanation, evidence_line_ids FROM audit_findings "
        "ORDER BY finding_id"
    ).fetchall()
    return [
        Finding(
            finding_id=r[0],
            statement_id=r[1],
            line_id=r[2],
            anomaly_type=r[3],
            charged_inr=Decimal(r[4]),
            expected_inr=Decimal(r[5]),
            rule_id=r[6],
            clause_id=r[7],
            explanation=r[8],
            evidence_line_ids=tuple(x for x in str(r[9]).split(",") if x),
        )
        for r in rows
    ]


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def evaluate(
    findings: Sequence[Finding],
    labels: Sequence[Label],
    skips: Mapping[str, RuleResult] | None = None,
) -> dict[str, Any]:
    """Precision, recall and F1 per anomaly type and overall, with every FP and FN explained.

    ``skips`` (the rule results of a fresh run) lets an FN say whether the rule skipped the line
    as not checkable or undecidable, rather than just "not flagged".
    """
    label_by_key = {(lb.statement_id, lb.anomaly_type): lb for lb in labels}
    labels_by_statement: dict[str, list[Label]] = {}
    for lb in labels:
        labels_by_statement.setdefault(lb.statement_id, []).append(lb)
    finding_keys = {(f.statement_id, f.anomaly_type) for f in findings}
    findings_by_statement: dict[str, list[Finding]] = {}
    for f in findings:
        findings_by_statement.setdefault(f.statement_id, []).append(f)
    skip_reason: dict[tuple[str, str | None], str] = {}
    for result in (skips or {}).values():
        for s in result.skipped:
            detail = f": {s.detail}" if s.detail else ""
            text = f"{result.anomaly_type} rule skipped it ({s.kind}{detail})"
            skip_reason[(s.statement_id, s.line_id)] = text
            skip_reason.setdefault((s.statement_id, None), text)

    per_type: dict[str, dict[str, Any]] = {}
    false_positives: list[dict[str, Any]] = []
    false_negatives: list[dict[str, Any]] = []
    totals = {"tp": 0, "fp": 0, "fn": 0, "line_match": 0}
    for anomaly_type in ANOMALY_TYPES:
        tp = fp = fn = line_match = 0
        for f in (f for f in findings if f.anomaly_type == anomaly_type):
            label = label_by_key.get((f.statement_id, anomaly_type))
            if label is not None:
                tp += 1
                line_match += label.line_id == f.line_id
                continue
            fp += 1
            others = labels_by_statement.get(f.statement_id, [])
            reason = (
                f"statement carries a different injected anomaly ({others[0].anomaly_type} on "
                f"{others[0].line_id})"
                if others
                else "no injected anomaly on this statement"
            )
            false_positives.append(
                {
                    "finding_id": f.finding_id,
                    "statement_id": f.statement_id,
                    "line_id": f.line_id,
                    "anomaly_type": anomaly_type,
                    "charged_inr": str(f.charged_inr),
                    "expected_inr": str(f.expected_inr),
                    "reason": f"{reason}; engine: {f.explanation}",
                }
            )
        for label in (lb for lb in labels if lb.anomaly_type == anomaly_type):
            if (label.statement_id, anomaly_type) in finding_keys:
                continue
            fn += 1
            other = findings_by_statement.get(label.statement_id, [])
            reason = skip_reason.get(
                (label.statement_id, label.line_id),
                (
                    f"engine flagged {other[0].anomaly_type} on {other[0].line_id} instead"
                    if other
                    else "rule evaluated the line and saw no violation"
                ),
            )
            false_negatives.append(
                {
                    "anomaly_id": label.anomaly_id,
                    "statement_id": label.statement_id,
                    "line_id": label.line_id,
                    "anomaly_type": anomaly_type,
                    "charged_inr": str(label.charged_inr),
                    "expected_inr": str(label.expected_inr),
                    "label_note": label.note,
                    "reason": reason,
                }
            )
        per_type[anomaly_type] = {
            "labels": tp + fn,
            "findings": tp + fp,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            **_prf(tp, fp, fn),
            "line_agreement": round(line_match / tp, 4) if tp else None,
        }
        totals["tp"] += tp
        totals["fp"] += fp
        totals["fn"] += fn
        totals["line_match"] += line_match
    unknown = sorted({f.anomaly_type for f in findings} - set(ANOMALY_TYPES))
    labelled = set(labels_by_statement)
    clean_fp = sum(1 for f in findings if f.statement_id not in labelled)
    overall = {
        "labels": len(labels),
        "findings": len(findings),
        "tp": totals["tp"],
        "fp": totals["fp"],
        "fn": totals["fn"],
        **_prf(totals["tp"], totals["fp"], totals["fn"]),
        "line_agreement": round(totals["line_match"] / totals["tp"], 4) if totals["tp"] else None,
        "findings_on_clean_statements": clean_fp,
        "macro_f1": round(sum(v["f1"] for v in per_type.values()) / len(per_type), 4),
    }
    return {
        "match": "same statement_id and anomaly_type (line_id agreement reported separately)",
        "per_type": per_type,
        "overall": overall,
        "unknown_types": unknown,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def save_report(report: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
