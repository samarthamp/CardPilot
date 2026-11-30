# Experiment `pilot_effort`

Golden set: `evals/golden/v1/dev.jsonl` (sha256 `aa2eac545db4…`, 30 items). Accuracy in % with Wilson 95% CIs over decided items; errors count as wrong; pending = waiting for the judge. Card and category answers compared through the catalog alias map (778 forms).

## Accuracy

| Arm | Scored | Correct | Accuracy [95% CI] | CR CI (template) | CR CI (source) | Pending | Errors | Missing |
|---|---|---|---|---|---|---|---|---|
| A5 | 30 | 30 | 100.0 [88.6, 100.0] | [100.0, 100.0] | [100.0, 100.0] | 0 | 0 | 0 |
| A5-high | 30 | 30 | 100.0 [88.6, 100.0] | [100.0, 100.0] | [100.0, 100.0] | 0 | 0 | 0 |

## Accuracy by question type

| Arm | T1 | T2 | T3 | T5 | T6 |
|---|---|---|---|---|---|
| A5 | 100.0 [51.0, 100.0] (n=4) | 100.0 [67.6, 100.0] (n=8) | 100.0 [67.6, 100.0] (n=8) | 100.0 [64.6, 100.0] (n=7) | 100.0 [43.9, 100.0] (n=3) |
| A5-high | 100.0 [51.0, 100.0] (n=4) | 100.0 [67.6, 100.0] (n=8) | 100.0 [67.6, 100.0] (n=8) | 100.0 [64.6, 100.0] (n=7) | 100.0 [43.9, 100.0] (n=3) |

## Planned comparisons (exact McNemar, Holm-adjusted)

| A vs B | Paired n | b (A only) | c (B only) | p | p (Holm) | Δ accuracy [95% CI] |
|---|---|---|---|---|---|---|
| A5 vs A5-high | 30 | 0 | 0 | 1.0000 | 1.0000 | 0.0 [0.0, 0.0] |

## Abstention (positives: T6) and routing

| Arm | Abst. P | Abst. R | Abst. F1 | Route exact | Citation precision |
|---|---|---|---|---|---|
| A5 | 100.0 | 100.0 | 100.0 | 60.0 | 30.2 |
| A5-high | 100.0 | 100.0 | 100.0 | 66.7 | 30.1 |

## Cost and latency

| Arm | Calls/q | Tokens in/q | Tokens out/q | Notional $ | $ per correct | Latency p50 (ms) | p95 (ms) |
|---|---|---|---|---|---|---|---|
| A5 | 3.03 | 6 | 1373 | 2.4489 | 0.0816 | 13104 | 28175 |
| A5-high | 3.10 | 6 | 1559 | 2.3454 | 0.0782 | 14683 | 32959 |
