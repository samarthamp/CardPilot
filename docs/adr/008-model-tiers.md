# ADR-008: Opus throughout; weaker models only as comparison arms

- **Status:** accepted (2026-11-21)

## Context

Every LLM call goes to Claude through the CLI (ADR-001), and each kind of call is a *role* in `configs/default.yaml` with its own model and effort level. The calls fall into three groups, and a wrong call costs something different in each:

| Group | Roles | What a weak call costs |
|---|---|---|
| Ground truth | `extractor`, `kg_extractor`, `generator`, `critic`, `paraphraser`, `paraphraser_train`, `judge`, `failure_tagger` | A silent error corrupts the answer key or the grades for every arm, or costs human review time |
| The copilot under test | `router`, `query_gen`, `synthesis`, `agent` | Nothing is lost, but this is the experimental condition, so it must be identical across arms |
| Comparison and plumbing | `mid`, `cheap`, `smoke` | Nothing |

Ground-truth roles are low volume (~350 calls) but carry the credibility of every result. The copilot's roles are most of the calls (~5k+).

## Decision

1. **Ground truth uses Opus 5.5.** Effort is *high* where the output is itself an answer key or a grade (catalog facts, golden-set drafting and critique, the judge) and *medium* for the rest.
2. **The copilot under test also uses Opus 5.5, at medium effort, identical in every arm.** A pilot on ~30 development questions (not from the golden set) compares medium with high before the headline experiment. If high is clearly better, every arm moves to high together.
3. **Sonnet 5.5 (`mid`) and Haiku 5.5 (`cheap`) appear only as the E5 model-tier arms**, run against the Opus default on the vector-only (A1) and routed (A5) arms.
4. Effort is always set explicitly (the models have different defaults) and is part of the cache key. `xhigh` and `max` are not used; they would make latency numbers unrepresentative.

## Consequences

- The headline results describe the *best-case* copilot: the strongest model available, held constant.
- RQ5 ("do stronger models shrink the structured stores' advantage?") is answered from the other side: do Sonnet and Haiku *widen* the gap that Opus shows? The contrast is the same, just measured downward.
- Notional cost roughly doubles against a Sonnet-based copilot (≈ $270 vs ≈ $165 list price for the whole project). The binding constraint is subscription quota, so long runs rely on the resumable cache and the usage-window handling in `LLMClient`.
- Claude grades Claude (the judge and the copilot are the same model family). About 65% of items are scored deterministically and the judge is calibrated against human labels (κ / Scott's π). The README states this as a limitation.

## Alternatives considered

- **Sonnet as the copilot, Opus for ground truth:** the realistic production configuration and half the cost. It was the initial proposal; rejected in favour of best-case quality for the copilot.
- **Haiku or low effort anywhere in the copilot or ground truth:** cheapest, but the risk of quality loss in the things being measured or trusted was judged not worth it. Weaker models are measured, not assumed.
