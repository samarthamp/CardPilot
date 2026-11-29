# Golden set v1: router-train split and dev set

Built by `cardpilot golden router-train` (`src/cardpilot/evaluation/golden/router_train.py`);
re-check with `cardpilot golden overlap`. The golden set itself is drafted in `draft/`
(see `draft/README.md`); the freeze step will freeze it as `questions.jsonl`.

## Files

- `router_train.jsonl`: training data of the learned router A6. The label of an
  item is `gold.stores` (`vector` / `graph` / `sql`, multi-label); an empty list means
  out of scope (`none`). Load it with `cardpilot.router.learned.training_data`.
- `dev.jsonl`: held-out items with computed gold for the effort pilot (same
  `GoldenItem` schema as v1, so `cardpilot eval run` can use it).
- `build_log.json` (`router_train_split`): counts, overlap checks, ledger runs, prompts.

## Counts

| file | total | T1 | T2 | T3 | T4 | T5 | T6 |
|---|---|---|---|---|---|---|---|
| router_train | 800 | 154 | 157 | 146 | 72 | 157 | 114 |
| dev | 30 | 4 | 8 | 8 | 0 | 7 | 3 |

Router labels in `router_train.jsonl`: graph 366, none 114, sql 303, vector 343 (an item can carry several).

## Disjointness (acceptance: all 0)

| check | template ids | chunk ids | near-duplicate questions |
|---|---|---|---|
| router train vs v1 | 0 | 0 | 0 |
| dev vs v1 | 0 | 0 | 0 |
| dev vs router train | 0 | 0 | 0 |
| router train vs dev | 0 | 0 | 0 |

Against v1 means every draft item, kept and rejected. Template ids: router-train uses
each T2/T3/T5 family's reserved `.c` variant and `<t6 template>.c`; the dev set uses
`.d` variants defined in `router_train.py`; T1/T4-like items have no template. Chunk ids:
every chunk an item cites (`gold.evidence_ids`, `meta.span_chunk_ids`,
`meta.quote_chunk_ids`, T4 `meta.versions`); T1/T4-like items are drafted only from
chunks no v1 or dev item cites. Near-duplicates: `draft.normalize_question` equality or
content-token Jaccard ≥ 0.7, as in the drafts.

Templated T5 items cite fee-schedule and RBI-clause chunks that v1 also cites; in
router-train these ids are moved from `gold.evidence_ids` to
`meta.withheld_chunk_ids` (116 items,
24 distinct chunks). The stores label is kept
(it is what the gold rests on). Dev items never cite a chunk v1 cites.

Templated items also avoid v1's parameter slices and cardholders, and router-train
avoids the dev set's slices, cardholders and charges. Gold values of templated items
come from the same code as v1 (`t2.py`, `t3.py`, `t5.py`); router-train items were not
critic-reviewed (only their question and stores are used), dev items were (v1's
`critic`).

## How

- T2/T3/T5: v1's builders with the `.c` (router-train) or `.d` (dev) template, new
  slices, then `paraphraser_train` with this split's own prompt
  (`golden_router_train_paraphraser*.v1`).
- T1-like: one question per unused structural chunk (2025 Directions, card documents,
  distractor regulations), `paraphraser_train` with `golden_router_train_t1*.v1`; the
  verbatim support quote is checked.
- T4-like: 2022 Master Direction -> 2025 Directions clause pairs v1 does not use (the
  KG's correspondence extraction), plus dated card-term notices (HDFC Regalia Gold 2026,
  Axis ACE 2024 revision); stores `graph`+`vector` (clause pairs) or `vector` (card
  notices).
- T6-like: `paraphraser_train` writes out-of-scope questions in v1's five kinds, avoiding
  v1's subjects; each needs a guard term that does not occur in the corpus. Dev T6
  items are hand-written.

Live calls: 48 (ledger runs `golden-rt-20261129-093222`, `golden-rt-20261129-112820`, `golden-rt-20261129-113308`, `golden-rt-20261129-114312`, `golden-rt-20261129-115219`), notional $5.35.
