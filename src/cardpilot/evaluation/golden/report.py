"""The draft's build log (``build_log.json``) and README, regenerated after every build."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cardpilot.evaluation.golden.draft import AS_OF, DraftResult
from cardpilot.llm.ledger import read_entries

LOG_NAME = "build_log.json"
TYPES = ("T1", "T2", "T3", "T4", "T5", "T6")


def ledger_totals(paths: list[Path]) -> dict[str, Any]:
    """Calls, live calls, tokens and notional $ over ledger files (live = actually spent)."""
    entries = read_entries([p for p in paths if p.exists()])
    live = [e for e in entries if not e["cache_hit"] and not e.get("error")]
    return {
        "requests": len(entries),
        "live_calls": len(live),
        "errors": sum(1 for e in entries if e.get("error")),
        "input_tokens": sum(e["input_tokens"] for e in live),
        "cache_read_tokens": sum(e["cache_read_tokens"] for e in live),
        "cache_creation_tokens": sum(e["cache_creation_tokens"] for e in live),
        "output_tokens": sum(e["output_tokens"] for e in live),
        "notional_usd": round(sum(e["notional_cost_usd"] for e in live), 4),
        "by_role": {
            role: sum(1 for e in live if e["role"] == role)
            for role in sorted({str(e["role"]) for e in live})
        },
    }


def record_build(
    out_dir: Path, result: DraftResult, *, run_id: str, ledger: Path, extra: dict[str, Any]
) -> dict[str, Any]:
    path = out_dir / LOG_NAME
    log: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
    pool = result.kept or result.rejected
    sample = pool[0] if pool else None
    runs = sorted(ledger.parent.glob(f"golden-{result.type.lower()}-*.jsonl"))
    entry = {
        "drafted": len(result.kept) + len(result.rejected),
        "kept": len(result.kept),
        "rejected": len(result.rejected),
        "reject_reasons": result.reason_counts(),
        "problems": result.problems,
        "run_id": run_id,
        # Every run of this type (re-runs are served from the cache, so only the first spends).
        "ledger_runs": [p.stem for p in runs],
        "ledger": ledger_totals(runs),
        "prompts": sample.meta.get("prompts", {}) if sample else {},
        "roles": sample.meta.get("roles", {}) if sample else {},
        **extra,
    }
    log[result.type] = entry
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(log, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    write_readme(out_dir, log)
    return entry


def write_readme(out_dir: Path, log: dict[str, Any]) -> None:
    lines = [
        "# Golden set v1: DRAFT (not frozen)",
        "",
        "Drafted by `cardpilot golden draft --type T1|T2|T3|T4|T5|T6`. **Nothing here is frozen**:",
        "the H2 human review checks these files, then the freeze step freezes",
        "`evals/golden/v1/questions.jsonl` and records its sha256.",
        "",
        f'"Today" for every question is {AS_OF.isoformat()}.',
        "",
        "## Files",
        "",
        "- `t1.jsonl` ... `t6.jsonl`: kept items (one `GoldenItem` per line, canonical form:",
        "  sorted by qid, keys sorted).",
        "- `rejected_*.jsonl`: items rejected by the critic, the deterministic post-checks or the",
        "  near-duplicate filter, also as `GoldenItem` records, with `meta.reject = {stage,",
        "  reason_code, note}`, for the H2 filter audit (critics wrongly reject 10-15% of good",
        "  items).",
        "- `build_log.json`: counts, reasons, ledger totals, prompt versions and roles per type.",
        "",
        "Useful `meta` fields for review: `support_quote` (T1: verbatim span of the evidence",
        "chunk; T4: `support_quotes.{old,new}`), `span_chunk_ids` (T1: every structural or fixed",
        "chunk containing the span), `versions` (T4: both versions with key, in-force period and",
        "chunks), `as_of_date` (T4), `critic` (verdict, reason code, note), `flags` (e.g.",
        "`leaky_ngram`, `value_coerced`, `kg_key_not_in_graph`, `paraphrase_fallback`), `leak`",
        "(longest run of content words shared with the evidence). Templated T2/T3/T5 items add",
        "`family`, `template_text` (before paraphrase), `keep` (strings the paraphrase had to keep",
        "verbatim), `computation` (how the gold was computed), `value_labels` (card ids to names),",
        "`user_id` (T3/T5: whose records the question is about), `gold_sql` (T3: the exact query",
        "that gives the value) and `graph_check` (T2: the graph template the gold was compared",
        "with).",
        "",
        "After re-chunking, `cardpilot golden remap` recomputes every T1/T4 chunk evidence id "
        "from the",
        "verbatim quotes (graph ids and qids are unchanged). T5 chunk ids come from code (the",
        "catalog fact's quote, the clause's chunks): re-run `cardpilot golden draft --type T5` "
        "instead",
        "(paraphrases come from the cache).",
        "",
        "## How each type was drafted",
        "",
        "- **T1 lookup**: `generator` drafts cardholder questions from single structural chunks",
        "  in three groups (2025 Directions, card documents, distractor regulations; each group's",
        "  chunks in the system prompt, shared by its calls), then `critic` (same chunks in its",
        "  system prompt) applies the H2 criteria. Post-checks: the quote is a span of the cited",
        "  chunk, value fits its type, leakage flag, near-duplicates, schema.",
        "- **T4 temporal**: seeds of version pairs: (a) ¶23(5) of the 2025 Directions vs its",
        "  2026 substitution from 2027-04-01; (b) 2022 Master Direction -> 2025 Directions",
        "  (the KG agent's correspondence extraction, clause texts from the regulation graph);",
        "  (c) the 7 March 2024 amendment of the 2022 MD; (d) dated card-term revisions. Evidence:",
        "  `kg:Clause:<key>` of both versions plus the chunks holding the quotes (card revisions:",
        "  chunks only, stores `[vector]`).",
        "- **T6 unanswerable**: five templates (non-existent cards, real cards not in the",
        "  corpus, unannounced future changes, out-of-domain requests, unstated card facts), a",
        "  corpus guard (template terms must not occur in the chunks), `paraphraser`, then",
        "  `critic` with the corpus inventory and the 4 lexically closest chunks per item.",
        "- **T2 relational / T3 aggregation / T5 compositional**: templated questions whose gold",
        "  is computed by code, never by an LLM. T2 from the verified catalog",
        "  (`data/catalog/cards.yaml`, plus the warehouse merchants for brand membership),",
        "  compared afterwards with the matching graph template (`build_log.json` ->",
        "  `graph_check`). T3 by hand-written SQL run directly on the warehouse (complete months",
        '  Oct 2025 - Aug 2026 only, calendar quarters, spend net of refunds unless "gross", fee',
        "  totals stating GST). T5 charge verdicts from the injected anomalies in the eval-only",
        "  `labels.duckdb`, each re-derived from the records and the card's fee schedule (+ the",
        "  RBI clause in force, bank-issued cards only; no RBI questions about SBI Card), and",
        '  card-choice what-ifs computed per purchase under an explicit reading ("if all of that',
        '  spend had been on that card"), kept only when robust to caps, refunds and point',
        "  flooring. Then `paraphraser` (card names, amounts, dates, merchants, GST",
        "  wording and the what-if clause kept verbatim, else the template text is kept), a",
        "  near-duplicate check against `sql_examples.yaml` and the other drafts, and `critic`",
        "  (paraphrase faithfulness and realism; it does not redo the arithmetic).",
        "  Set gold values use card ids (score with an alias map from card names to ids).",
        "",
        "## Counts",
        "",
        "| type | drafted | kept | rejected | live calls (all runs) | notional $ | latest run |",
        "|---|---|---|---|---|---|---|",
    ]
    for qtype in TYPES:
        e = log.get(qtype)
        if not e:
            continue
        lines.append(
            f"| {qtype} | {e['drafted']} | {e['kept']} | {e['rejected']} | "
            f"{e['ledger']['live_calls']} | {e['ledger']['notional_usd']:.2f} | `{e['run_id']}` |"
        )
    lines += ["", "## Rejections by stage and reason", ""]
    for qtype in TYPES:
        e = log.get(qtype)
        if e:
            reasons = ", ".join(f"{k} {v}" for k, v in e["reject_reasons"].items()) or "none"
            lines.append(f"- {qtype}: {reasons}")
    families = [(q, log[q]["families"]) for q in TYPES if q in log and log[q].get("families")]
    if families:
        lines += [
            "",
            "## Template families (T2, T3, T5)",
            "",
            "Each family has three variants; v1 uses the first two, the third is reserved for the",
            "router-train split, which needs templates disjoint from v1.",
            "",
        ]
        for qtype, fams in families:
            kept = log[qtype].get("kept_by_family", {})
            for fid, f in fams.items():
                lines.append(
                    f"- {qtype} `{fid}` ({kept.get(fid, 0)} kept): {f['description']}; v1 "
                    + ", ".join(f"`{t}`" for t in f["v1_templates"])
                    + "; reserved "
                    + ", ".join(f"`{t}`" for t in f["reserved_for_router_train"])
                )
    check = (log.get("T2") or {}).get("graph_check")
    if isinstance(check, dict) and "checked" in check:
        lines += [
            "",
            "## T2 graph-template consistency",
            "",
            f"{check['checked']} kept T2 items have a matching graph template; "
            f"{check['agree']} agree "
            f"with the computed gold, {len(check['disagreements'])} disagree "
            f"({check['no_template']} have no matching template).",
        ]
        for d in check["disagreements"]:
            lines.append(f"- `{d['qid']}` ({d['template']}): gold {d['gold']}, graph {d['graph']}")
    lines += ["", "## Models and prompts", ""]
    for qtype in TYPES:
        e = log.get(qtype)
        if not e:
            continue
        roles = ", ".join(
            f"{r} = {spec.get('model')} ({spec.get('effort')})" for r, spec in e["roles"].items()
        )
        prompts = ", ".join(f"`{v}`" for v in e["prompts"].values())
        lines.append(f"- {qtype}: {roles}; prompts {prompts}")
    (out_dir / "README.md").write_text("\n".join(lines) + "\n")
