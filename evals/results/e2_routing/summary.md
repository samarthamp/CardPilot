# E2-lite: routing accuracy on golden set v1

Golden set: `evals/golden/v1/questions.jsonl`. Exact = the chosen store set equals the gold stores (empty = out of scope). A6/A7 routed every question directly (0 LLM calls); A5 from recorded runs (1 LLM call per question).

| Router | n | Exact | T1 | T2 | T3 | T4 | T5 | T6 | vector F1 | graph F1 | sql F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A6 learned | 301 | 0.870 | 0.95 | 0.93 | 0.93 | 0.70 | 0.92 | 0.65 | 0.94 | 0.90 | 1.00 |
| A7 rules | 301 | 0.575 | 0.55 | 1.00 | 0.64 | 0.52 | 0.56 | 0.00 | 0.69 | 0.76 | 0.89 |
| A5 LLM | 301 | 0.731 | 0.67 | 0.36 | 0.98 | 0.67 | 0.83 | 0.91 | 0.82 | 0.90 | 1.00 |
