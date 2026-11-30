# Failure analysis (E1, golden set v1)

**Method.** This analysis is deterministic and made no new LLM calls.
- **Verdicts:** recomputed for every (arm, question) with the summarizer's own scorer plus the judge's verdicts on free text (`evaluation/summarize._arm_summary`).
- **Inputs:** each record's route, its answer text, and its evidence ids.
- **Scope:** error counts are A5 30/301 and A9 16/301.

## 1. The agent's edge is follow-up queries on late fees

T5 compositional questions, correct answers by template family:

| Family | n | A3 SQL only | A5 routed | A9 agent |
|---|---|---|---|---|
| late-fee verdict | 12 | 12 | **3** | 10 |
| late-fee amount | 6 | 5 | **1** | 4 |
| what-if: best card | 9 | 0 | 8 | 9 |
| what-if: cashback amount | 6 | 0 | 4 | 5 |
| annual-fee / forex / interest verdicts | 26 | 24 | 25 | 25 |

**Why A5 fails on late fees.** A late fee on statement N depends on statement N−1: its due date, its minimum due, and what was paid within 3 days of that date.
- **The narrow sub-question.** A5's router writes one SQL sub-question per store, and it fetches only the statement named in the question.
- **The result:** 14 of A5's 18 late-fee answers say the previous statement is missing from the evidence, and 10 decline to give a verdict.
- **The agent recovers:** it notices the gap and issues a follow-up query. Only 1 of A9's late-fee answers hedges.

This mechanism accounts for most of A9's +4.7 pp over A5:
- **A9-only correct:** 17 items, 10 of them late-fee items.
- **A5-only correct:** 3 items.

**The fix it suggests.** Let the routed workflow add one corrective SQL step, or teach the router's SQL sub-question to fetch the previous cycle for charge questions. That would likely close most of the gap at a fraction of the agent's cost (1.6× calls, 1.8× cost per correct answer).

## 2. SQL-only "solves" charge questions through the audit shortcut

**The shortcut.** A3 (SQL only) answers 41 of the 44 T5 charge questions (late fee, annual fee, forex, interest) by quoting the statement audit's verdict. The audit engine writes its findings to a warehouse table, `audit_findings`, which text-to-SQL may read. A5 and A9 mention the audit in only 2 of 44 each; they compute the verdict from statements, payments and rules.

**What it means:**
- **The design is legitimate:** a real copilot should use its own audit.
- **But A3's T5 score measures retrieval of a precomputed verdict, not composition.** The audit and the gold agree by construction: both apply the same written rules, so audit F1 is 1.000.
- **The pure composition test is the what-if questions,** which need graph reward rules plus SQL spend. There A3 scores 0/15, A5 12/15 and A9 14/15.
- **To be fair:** a T5 run with `audit_findings` hidden from text-to-SQL would separate the two. That run is parked.

**A correction to an earlier draft.** A first check of A3's evidence ids found no `audit_findings` rows and wrongly ruled the shortcut out. Those answers cite a query-level id (`sql:query:<hash>`), not rows. Their answer text settles it.

## 3. Routing is not where the routed workflow loses

**A5's 30 errors:**
- 27 are wrong answers given *with all the needed stores routed*;
- 3 are abstentions on answerable questions;
- **0 come from a missing store.**

This matches the oracle result: A8, routing exactly by the gold stores, scores 90.7% against A5's 90.0% (p = 1.0). A5's 81 inexact routes are 76 supersets, which cost calls but not accuracy.

**Where the 27 sit:**
- T5: 17, mostly late fees (§1);
- T2 relational: 5, set answers with an extra or missing card;
- T1: 2;
- T4: 2;
- T3: 1.

## 4. Gold-scope artefacts in T2 "issuer" questions

**The mismatch.** Questions like "Which HDFC Bank cards waive the fuel surcharge?" have gold restricted to the 15 catalog cards. But the corpus (HDFC's fee schedule) describes many more HDFC cards, so answers naming e.g. *Pixel Go* are scored wrong.

**The impact:** 3 of A9's 16 errors and 1 of A5's are of this kind.

**The fix for v2:** word these templates "among the 15 cards in this benchmark", or widen the gold to every card the corpus describes.

## 5. The agent's remaining errors

A9's 16 errors are spread out: T1 3, T2 5 (3 of them §4), T3 1, T4 1, T5 6. No single mechanism dominates. Examples:
- **An abstention** on a card variant outside the catalog (Axis Reserve).
- **A reward-expiry period** answered from the wrong document.
- **A cap-group set** that listed "departmental stores" and "movies" (document wording) against the gold's catalog categories (grocery, entertainment). This one is partly a scoring artefact of category naming.

## What this suggests next

1. **A corrective SQL step in the routed workflow** for charge questions (§1). It's cheaper than escalating to the agent.
2. **T5 with `audit_findings` hidden** from text-to-SQL, to measure composition rather than lookup (§2).
3. **T2 issuer wording or gold scope** fixed in a v2 golden set (§4).
4. **An end-to-end run of A6 (learned router):** it routes more exactly than the LLM router (0.870 vs 0.731). Does that hold for answers too?
