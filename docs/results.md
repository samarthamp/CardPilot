# Results (draft, 2026-11-29)

> **Status:** E0, E1 (all seven arms) and E2-lite are final. Failure analysis: [failure_analysis.md](failure_analysis.md). Every number comes from `evals/results/` and is reproducible from the frozen golden set.

## Setup in one paragraph

**Golden set.** Golden set v1 has 301 questions over six types. It is frozen with sha256 `7bbe72cd…` (`evals/golden/v1/questions.jsonl`). The types:
- T1 lookup (58) and T4 temporal (27): drafted by an LLM and verified by a human (H2);
- T2 relational (59), T3 aggregation (55) and T5 compositional (59): templated, with gold computed by code;
- T6 unanswerable (43): templated, with a corpus guard.

**Stores.**
- A corpus of 45 issuer and RBI documents.
- A verified card catalog: 15 Indian credit cards, 373 facts, with human-verified extraction precision of 97.2%.
- A knowledge graph: Neo4j, 1,243 nodes.
- A synthetic transaction warehouse: DuckDB, ~118k transactions, 10.6k statements, 424 injected billing anomalies.

**The copilot.**
- Claude Opus 5.5 at medium effort for every role. A pilot on 30 held-out questions found no gain from high effort: 30/30 both ways.
- All calls go through a sealed, cached CLI wrapper.
- Accuracy is reported with Wilson 95% CIs; arm comparisons use exact McNemar tests with Holm adjustment.

## E0 · Retrieval ablation (no LLM calls)

Twenty retrieval configurations, crossing chunker × embedder × BM25/dense/hybrid × rerank, are scored by whether a retrieved chunk contains the item's verbatim support quote. A chunk counts only from documents in force on the question's date.

| Slice | Best configuration | nDCG@10 | hit@5 | Config used by A1 |
|---|---|---|---|---|
| T1 lookup (58) | structural / qwen3-0.6b / dense + rerank | **0.755** | 0.862 | structural / bge-base / hybrid + rerank: 0.722 (within CI) |
| T4 temporal (27) | structural / bge-base / hybrid + rerank | **0.662** | – | same |

**What E0 shows**
- **Reranking is the biggest lever.** T1 nDCG@10 goes from 0.34 to 0.57 for BM25, and from 0.55 to 0.71 for bge-base dense.
- **Structural chunks beat fixed-size chunks:** best 0.755 against 0.657.
- **The embedder matters less once you rerank.**
- **Cost:** reranking adds ~0.6 s per query.

## E1 · Architecture × question type (headline)

Accuracy in %, with Wilson 95% CIs. n = 301 per arm.

| Arm | Overall | T1 lookup | T2 relational | T3 aggregation | T4 temporal | T5 compositional | T6 abstain |
|---|---|---|---|---|---|---|---|
| A1 vector only | 43.5 [38.0, 49.2] | **87.9** | 27.1 | 0.0 | 77.8 | 0.0 | 100 |
| A2 graph only | 54.2 [48.5, 59.7] | 75.9 | **96.6** | 0.0 | 77.8 | 0.0 | 95.3 |
| A3 SQL only | 45.8 [40.3, 51.5] | 0.0 | 0.0 | **98.2** | 0.0 | 69.5 | 100 |
| **A5 LLM-routed** | **90.0 [86.1, 92.9]** | 93.1 | 91.5 | 98.2 | 92.6 | 69.5 | 100 |
| A4 all stores, no routing | 90.7 [86.9, 93.5] | 96.6 | 88.1 | 98.2 | 96.3 | 74.6 | 95.3 |
| A8 oracle router | 90.7 [86.9, 93.5] | 87.9 | 96.6 | 98.2 | 92.6 | 72.9 | 100 |
| **A9 ReAct agent** | **94.7 [91.5, 96.7]** | 94.8 | 91.5 | 98.2 | 96.3 | **89.8** | 100 |

**Planned comparisons** (exact McNemar, Holm-adjusted):
- **A9 beats A5 by 4.7 pp [2.0, 7.6], p_Holm = 0.013** (17 items only A9 gets right, 3 only A5).
- A2 beats A1 by 10.6 pp, p_Holm = 0.0006.
- A5 vs A8 (oracle routing): −0.7 pp, p = 1.0.
- A1 vs A3 and A2 vs A3: no significant difference overall. Each wins different types, so the overall figures hide the pattern.
- A4 (query every store) vs A5 (routed): +0.7 pp, p = 1.0.

### RQ1: which store wins which question type?

The predicted pattern holds:
- **Lookups:** vector wins (87.9%).
- **Relational questions:** graph wins (96.6%).
- **Aggregations:** SQL wins (98.2%).
- **Compositional questions:** no single store wins outright. Only SQL reaches them at all, and see the caveat below.

The **LLM-routed copilot keeps nearly all of each specialist's strength** (90.0% overall, 91–98% on T1–T4) by sending each question to the right stores. It routes to *exactly* the gold stores 73% of the time (220/301). Of the 81 misses, 76 add an extra store and only 5 leave out a needed one, so imperfect routing mostly costs calls, not accuracy.

### RQ2: does agent autonomy pay for itself?

Partly, and exactly where predicted.
- **Accuracy:** the ReAct agent (A9) is the most accurate arm, **94.7% vs 90.0%** for the LLM-routed workflow (A5), a significant +4.7 pp.
- **Where the edge comes from:** nearly all of it is in **compositional questions (T5: 89.8% vs 69.5%)**. On T1–T4 and T6 the two are within a few points.
- **The price:**
  - **1.6× the LLM calls:** 4.55 vs 2.81 per question.
  - **1.8× the cost per correct answer:** $0.149 vs $0.081.
  - **Slower answers:** median 18.1 s vs 11.8 s, and p95 59 s vs 29 s.
- **A practical design:** route by default, and escalate to the agent only for multi-hop / compositional questions.

**Is routing the bottleneck? No.** An oracle router that queries exactly the gold stores (A8) scores 90.7%, no better than A5 (p = 1.0), though cheaper (1.8 calls per question). A5's routing misses are mostly *extra* stores, which cost calls but rarely accuracy. The workflow's gap to the agent is in composition (multi-step reasoning over several stores), not in store selection.

**Is routing worth it at all? Querying every store (A4) is as accurate (90.7%, p = 1.0 vs A5).**
- **What A4 gives up:** abstention is worse (F1 87.2 vs 96.6: it answered 2 of 43 unanswerable questions, as the graph-only arm did), and it's more expensive per question ($0.096 vs $0.073).
- **What it gains:** it's faster (p50 4.1 s, no router call before retrieval).
- **So at this corpus size, routing buys mostly safer abstention and lower cost,** not accuracy.

### Abstention

| Arm | Precision | Recall | F1 |
|---|---|---|---|
| A1 | 26.7 | 100 | 42.2 |
| A2 | 31.8 | 95.3 | 47.7 |
| A3 | 21.4 | 100 | 35.2 |
| A5 | 93.5 | 100 | 96.6 |
| A4 | 80.4 | 95.3 | 87.2 |
| A8 | 79.6 | 100 | 88.7 |
| **A9** | **97.7** | **100** | **98.9** |

Single-store arms abstain on everything outside their store, so their "I don't know" is mostly wrong (low precision). The graph arm answered 2 of 43 unanswerable questions.

### Cost and latency per question

| Arm | Calls | Notional $ | $ per correct | p50 latency |
|---|---|---|---|---|
| A1 | 1.00 | 0.048 | 0.109 | 6.1 s |
| A2 | 2.20 | 0.051 | 0.094 | 8.4 s |
| A3 | 0.71 | 0.014 | 0.030 | – (no call when there is no cardholder) |
| A5 | 2.81 | 0.073 | 0.081 | 11.8 s |
| A4 | 2.84 | 0.096 | 0.106 | 4.1 s |
| A8 | 1.80 | 0.053 | **0.059** | 0.2 s (cache) |
| A9 | 4.55 | 0.141 | 0.149 | 18.1 s |

The routed copilot costs more per question than any single-store arm, but less **per correct answer** than A1 or A2.

### What the failure analysis found ([failure_analysis.md](failure_analysis.md))

- **The agent's edge comes from follow-up queries on late fees.** A late fee on statement N depends on statement N−1, which A5's single SQL sub-question doesn't fetch.
  - A5 got 4/18 late-fee items right, and 14 of its answers say the previous statement is missing.
  - The agent fetches it and gets 14/18.
  - A corrective SQL step in the routed workflow would likely close most of the gap at a fraction of the agent's cost.
- **SQL-only's T5 score comes from an audit shortcut.** 41 of A3's 44 answers to charge questions quote the audit engine's verdict (`audit_findings`, queryable by text-to-SQL).
  - On the pure composition questions (what-ifs needing graph rates plus SQL spend), A3 scores 0/15, A5 12/15 and A9 14/15.
- **Routing is not where the routed workflow loses.** None of A5's 30 errors comes from a missing store.
- **Citation precision is 24–48%.** Answers cite more retrieved items than the gold evidence: correct, but loosely scoped.

## E2-lite · Learned and rule routers vs the LLM router (RQ3)

Every v1 question was routed directly by A6 and A7, with 0 LLM calls; A5's routes come from its E1 runs. "Exact" means the chosen store set equals the gold stores (empty = out of scope).

| Router | Exact | T1 | T2 | T3 | T4 | T5 | T6 | LLM calls for routing |
|---|---|---|---|---|---|---|---|---|
| **A6 learned** (bge-base + logistic regression) | **0.870** | 0.95 | 0.93 | 0.93 | 0.70 | 0.92 | 0.65 | **0** |
| A5 LLM router (Opus) | 0.731 | 0.67 | 0.36 | 0.98 | 0.67 | 0.83 | 0.91 | 1 per question |
| A7 keyword rules | 0.575 | 0.55 | 1.00 | 0.64 | 0.52 | 0.56 | 0.00 | 0 |

**A cheap learned router matches the gold routes more often than the LLM router, at zero routing cost.**
- **The setup:** it was trained on 800 router-train questions that share no templates, chunks or near-duplicates with v1.
- **Its weak spots:** out-of-scope questions (T6 0.65, where the LLM router excels at 0.91) and temporal ones (T4).
- **The caveat:** A6 learned the same labelling convention the gold set uses, while A5's misses are mostly extra stores that rarely hurt answers (see A8). So this measures routing agreement, not answer quality.
- **The open experiment:** whether A6 routing gives answers as good as A5's needs an end-to-end A6 run (parked).

## Limitations

- The transaction warehouse is **synthetic**: audit P/R/F1 of 1.000 shows that two implementations agree on the written rules, not real-world detection.
- **Closed world:** answers must come from the 45 documents. Five points cards have no stated point value, so they are "unknown", not zero.
- **Human verification:** H1 (catalog) by two reviewers. H2 covered T1/T4 only; templated gold is computed by code and spot-re-checked.
- **The judge** (Opus, high) grades free-text answers. Its agreement with a human was checked on 16 edge cases (15/16, κ 0.90), not a full calibration set.
- **One model family** (Claude); copilot effort was fixed by a pilot that hit its ceiling.
