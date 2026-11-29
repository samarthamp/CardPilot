# Golden set v1: DRAFT (not frozen)

Drafted by `cardpilot golden draft --type T1|T2|T3|T4|T5|T6`. **Nothing here is frozen**:
the H2 human review checks these files, then the freeze step freezes
`evals/golden/v1/questions.jsonl` and records its sha256.

"Today" for every question is 2026-11-21.

## Files

- `t1.jsonl` ... `t6.jsonl`: kept items (one `GoldenItem` per line, canonical form:
  sorted by qid, keys sorted).
- `rejected_*.jsonl`: items rejected by the critic, the deterministic post-checks or the
  near-duplicate filter, also as `GoldenItem` records, with `meta.reject = {stage,
  reason_code, note}`, for the H2 filter audit (critics wrongly reject 10-15% of good
  items).
- `build_log.json`: counts, reasons, ledger totals, prompt versions and roles per type.

Useful `meta` fields for review: `support_quote` (T1: verbatim span of the evidence
chunk; T4: `support_quotes.{old,new}`), `span_chunk_ids` (T1: every structural or fixed
chunk containing the span), `versions` (T4: both versions with key, in-force period and
chunks), `as_of_date` (T4), `critic` (verdict, reason code, note), `flags` (e.g.
`leaky_ngram`, `value_coerced`, `kg_key_not_in_graph`, `paraphrase_fallback`), `leak`
(longest run of content words shared with the evidence). Templated T2/T3/T5 items add
`family`, `template_text` (before paraphrase), `keep` (strings the paraphrase had to keep
verbatim), `computation` (how the gold was computed), `value_labels` (card ids to names),
`user_id` (T3/T5: whose records the question is about), `gold_sql` (T3: the exact query
that gives the value) and `graph_check` (T2: the graph template the gold was compared
with).

After re-chunking, `cardpilot golden remap` recomputes every T1/T4 chunk evidence id from the
verbatim quotes (graph ids and qids are unchanged). T5 chunk ids come from code (the
catalog fact's quote, the clause's chunks): re-run `cardpilot golden draft --type T5` instead
(paraphrases come from the cache).

## How each type was drafted

- **T1 lookup**: `generator` drafts cardholder questions from single structural chunks
  in three groups (2025 Directions, card documents, distractor regulations; each group's
  chunks in the system prompt, shared by its calls), then `critic` (same chunks in its
  system prompt) applies the H2 criteria. Post-checks: the quote is a span of the cited
  chunk, value fits its type, leakage flag, near-duplicates, schema.
- **T4 temporal**: seeds of version pairs: (a) ¶23(5) of the 2025 Directions vs its
  2026 substitution from 2027-04-01; (b) 2022 Master Direction -> 2025 Directions
  (the KG agent's correspondence extraction, clause texts from the regulation graph);
  (c) the 7 March 2024 amendment of the 2022 MD; (d) dated card-term revisions. Evidence:
  `kg:Clause:<key>` of both versions plus the chunks holding the quotes (card revisions:
  chunks only, stores `[vector]`).
- **T6 unanswerable**: five templates (non-existent cards, real cards not in the
  corpus, unannounced future changes, out-of-domain requests, unstated card facts), a
  corpus guard (template terms must not occur in the chunks), `paraphraser`, then
  `critic` with the corpus inventory and the 4 lexically closest chunks per item.
- **T2 relational / T3 aggregation / T5 compositional**: templated questions whose gold
  is computed by code, never by an LLM. T2 from the verified catalog
  (`data/catalog/cards.yaml`, plus the warehouse merchants for brand membership),
  compared afterwards with the matching graph template (`build_log.json` ->
  `graph_check`). T3 by hand-written SQL run directly on the warehouse (complete months
  Oct 2025 - Aug 2026 only, calendar quarters, spend net of refunds unless "gross", fee
  totals stating GST). T5 charge verdicts from the injected anomalies in the eval-only
  `labels.duckdb`, each re-derived from the records and the card's fee schedule (+ the
  RBI clause in force, bank-issued cards only; no RBI questions about SBI Card), and
  card-choice what-ifs computed per purchase under an explicit reading ("if all of that
  spend had been on that card"), kept only when robust to caps, refunds and point
  flooring. Then `paraphraser` (card names, amounts, dates, merchants, GST
  wording and the what-if clause kept verbatim, else the template text is kept), a
  near-duplicate check against `sql_examples.yaml` and the other drafts, and `critic`
  (paraphrase faithfulness and realism; it does not redo the arithmetic).
  Set gold values use card ids (score with an alias map from card names to ids).

## Counts

| type | drafted | kept | rejected | live calls (all runs) | notional $ | latest run |
|---|---|---|---|---|---|---|
| T1 | 60 | 58 | 2 | 11 | 2.52 | `golden-t1-20261122-093305` |
| T2 | 59 | 59 | 0 | 9 | 0.66 | `golden-t2-20261129-085717` |
| T3 | 56 | 55 | 1 | 13 | 0.69 | `golden-t3-20261129-090209` |
| T4 | 35 | 27 | 8 | 5 | 2.15 | `golden-t4-20261122-093308` |
| T5 | 59 | 59 | 0 | 9 | 0.69 | `golden-t5-20261129-090751` |
| T6 | 46 | 43 | 3 | 4 | 0.89 | `golden-t6-20261122-093302` |

## Rejections by stage and reason

- T1: critic:LEAKY 1, postcheck:NOT_SUPPORTED 1
- T2: none
- T3: critic:AMBIGUOUS 1
- T4: critic:UNREALISTIC 3, critic:WRONG_TYPE 5
- T5: none
- T6: critic:AMBIGUOUS 1, critic:UNREALISTIC 2

## Template families (T2, T3, T5)

Each family has three variants; v1 uses the first two, the third is reserved for the
router-train split, which needs templates disjoint from v1.

- T2 `t2-benefit` (4 kept): cards offering a benefit, optionally with a condition on it; v1 `t2-benefit.a`, `t2-benefit.b`; reserved `t2-benefit.c`
- T2 `t2-best-category` (5 kept): the card with the highest category-wide rupee reward rate; v1 `t2-best-category.a`, `t2-best-category.b`; reserved `t2-best-category.c`
- T2 `t2-best-merchant` (7 kept): the card with the highest rupee reward rate at a merchant brand; v1 `t2-best-merchant.a`, `t2-best-merchant.b`; reserved `t2-best-merchant.c`
- T2 `t2-cap-group` (4 kept): the spend categories that share one reward cap on a card; v1 `t2-cap-group.a`, `t2-cap-group.b`; reserved `t2-cap-group.c`
- T2 `t2-compare` (5 kept): which of two cards has the lower fee; v1 `t2-compare.a`, `t2-compare.b`; reserved `t2-compare.c`
- T2 `t2-exclusion` (5 kept): cards that exclude a spend category from rewards; v1 `t2-exclusion.a`, `t2-exclusion.b`; reserved `t2-exclusion.c`
- T2 `t2-exclusion-exception` (3 kept): cards that exclude a category but still earn at named merchants in it; v1 `t2-exclusion-exception.a`, `t2-exclusion-exception.b`; reserved `t2-exclusion-exception.c`
- T2 `t2-fee-and-benefit` (5 kept): cards meeting a fee threshold that also offer a benefit; v1 `t2-fee-and-benefit.a`, `t2-fee-and-benefit.b`; reserved `t2-fee-and-benefit.c`
- T2 `t2-fee-cap` (5 kept): cards whose fee of one kind is at most a threshold; v1 `t2-fee-cap.a`, `t2-fee-cap.b`; reserved `t2-fee-cap.c`
- T2 `t2-issuer` (5 kept): one issuer's cards that meet a condition; v1 `t2-issuer.a`, `t2-issuer.b`; reserved `t2-issuer.c`
- T2 `t2-merchant-rule` (7 kept): cards with a reward rule naming a merchant brand; v1 `t2-merchant-rule.a`, `t2-merchant-rule.b`; reserved `t2-merchant-rule.c`
- T2 `t2-network` (4 kept): cards available on a card network; v1 `t2-network.a`, `t2-network.b`; reserved `t2-network.c`
- T3 `t3-avg-monthly` (4 kept): average monthly net spend in a category; v1 `t3-avg-monthly.a`, `t3-avg-monthly.b`; reserved `t3-avg-monthly.c`
- T3 `t3-brand-spend` (5 kept): net spend at one merchant brand (all its outlets, any category); v1 `t3-brand-spend.a`, `t3-brand-spend.b`; reserved `t3-brand-spend.c`
- T3 `t3-card-cat-spend` (5 kept): net spend in one category on one of the cardholder's cards; v1 `t3-card-cat-spend.a`, `t3-card-cat-spend.b`; reserved `t3-card-cat-spend.c`
- T3 `t3-cat-spend` (7 kept): net spend in one category over a period; v1 `t3-cat-spend.a`, `t3-cat-spend.b`; reserved `t3-cat-spend.c`
- T3 `t3-compare` (5 kept): the change in category spend between two periods; v1 `t3-compare.a`, `t3-compare.b`; reserved `t3-compare.c`
- T3 `t3-count` (5 kept): a count of purchases; v1 `t3-count.a`, `t3-count.b`; reserved `t3-count.c`
- T3 `t3-fee-total` (6 kept): a fee type's total, with GST stated explicitly; v1 `t3-fee-total.a`, `t3-fee-total.b`; reserved `t3-fee-total.c`
- T3 `t3-gross` (3 kept): gross purchases (refunds not subtracted) in a category; v1 `t3-gross.a`, `t3-gross.b`; reserved `t3-gross.c`
- T3 `t3-international` (2 kept): net spend on international (foreign-currency) purchases, markup excluded; v1 `t3-international.a`, `t3-international.b`; reserved `t3-international.c`
- T3 `t3-largest` (4 kept): the largest single purchase; v1 `t3-largest.a`, `t3-largest.b`; reserved `t3-largest.c`
- T3 `t3-share` (4 kept): a category's share of total net spend; v1 `t3-share.a`, `t3-share.b`; reserved `t3-share.c`
- T3 `t3-top-category` (5 kept): the category with the highest net spend in a period; v1 `t3-top-category.a`, `t3-top-category.b`; reserved `t3-top-category.c`
- T5 `t5-late-fee-verdict` (12 kept): was a late fee correct under the card's fee schedule and the RBI rule in force; v1 `t5-late-fee-verdict.a`, `t5-late-fee-verdict.b`; reserved `t5-late-fee-verdict.c`
- T5 `t5-late-fee-amount` (6 kept): the late fee a statement should have carried, or the overcharge; v1 `t5-late-fee-amount.a`, `t5-late-fee-amount.b`; reserved `t5-late-fee-amount.c`
- T5 `t5-annual-fee-verdict` (8 kept): was an annual fee correct under the card's fee schedule (incl. its spend waiver); v1 `t5-annual-fee-verdict.a`, `t5-annual-fee-verdict.b`; reserved `t5-annual-fee-verdict.c`
- T5 `t5-forex-verdict` (9 kept): was a foreign-currency markup on one purchase correct under the card's fee schedule; v1 `t5-forex-verdict.a`, `t5-forex-verdict.b`; reserved `t5-forex-verdict.c`
- T5 `t5-interest-verdict` (9 kept): was interest correctly charged, given the previous bill's payment and the RBI rule; v1 `t5-interest-verdict.a`, `t5-interest-verdict.b`; reserved `t5-interest-verdict.c`
- T5 `t5-whatif-best` (9 kept): which of the cardholder's cards would have earned the most on a slice of spend; v1 `t5-whatif-best.a`, `t5-whatif-best.b`; reserved `t5-whatif-best.c`
- T5 `t5-whatif-amount` (6 kept): how much cashback one card would have earned on a slice of spend; v1 `t5-whatif-amount.a`, `t5-whatif-amount.b`; reserved `t5-whatif-amount.c`

## T2 graph-template consistency

55 kept T2 items have a matching graph template; 55 agree with the computed gold, 0 disagree (4 have no matching template).

## Models and prompts

- T1: critic = claude-opus-5-5 (high), generator = claude-opus-5-5 (high); prompts `golden_critic.v1@daf0feb6`, `golden_critic_rules_t1.v1@749123c3`, `golden_critic_system.v1@7535e051`, `golden_t1_generator.v1@5bebbfd4`, `golden_t1_generator_system.v1@f9a0c287`
- T2: critic = claude-opus-5-5 (high), paraphraser = claude-opus-5-5 (medium); prompts `golden_critic.v1@daf0feb6`, `golden_critic_rules_t2.v1@1ab8cbb3`, `golden_critic_system.v1@7535e051`, `golden_templated_paraphraser.v1@1fbb5299`, `golden_templated_paraphraser_system.v1@de279b64`
- T3: critic = claude-opus-5-5 (high), paraphraser = claude-opus-5-5 (medium); prompts `golden_critic.v1@daf0feb6`, `golden_critic_rules_t3.v1@7e77d7a0`, `golden_critic_system.v1@7535e051`, `golden_templated_paraphraser.v1@1fbb5299`, `golden_templated_paraphraser_system.v1@de279b64`
- T4: critic = claude-opus-5-5 (high), generator = claude-opus-5-5 (high); prompts `golden_critic.v1@daf0feb6`, `golden_critic_rules_t4.v1@ade1a269`, `golden_critic_system.v1@7535e051`, `golden_t4_generator.v1@7dde9364`, `golden_t4_generator_system.v1@f5ada4d1`
- T5: paraphraser = claude-opus-5-5 (medium), critic = claude-opus-5-5 (high); prompts `golden_templated_paraphraser_system.v1@de279b64`, `golden_templated_paraphraser.v1@1fbb5299`, `golden_critic_system.v1@7535e051`, `golden_critic.v1@daf0feb6`, `golden_critic_rules_t5.v1@0f1dd9cf`
- T6: critic = claude-opus-5-5 (high), paraphraser = claude-opus-5-5 (medium); prompts `golden_critic.v1@daf0feb6`, `golden_critic_rules_t6.v1@38d969de`, `golden_critic_system.v1@7535e051`, `golden_t6_paraphraser.v1@81fca0d0`, `golden_t6_paraphraser_system.v1@1a63b552`
