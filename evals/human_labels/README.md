# Human labels

Human labels that calibrate the benchmark's LLM judge (H3). They are plain
JSONL files kept in the repo as part of the methodology. The code that reads and writes them is
`src/cardpilot/evaluation/judge.py`.

## Workflow

1. `uv run cardpilot eval judge <exp>` grades the free-text answers. It writes
   `evals/results/<exp>/judgments.jsonl`.
2. `uv run cardpilot eval h3-sample <exp>` draws the labeling sample and writes the queue
   `judge_calibration_queue.jsonl`.
   - The sample has ~80 items from the judge-graded pool: free-text answers (T1, T4) and T5
     explanations.
   - Items are spread evenly over question type × arm, with one answer per question where
     possible, in random order.
3. The annotator labels every queue item. Each decision is one line in
   `judge_calibration.jsonl`.
4. `uv run cardpilot eval agreement <exp>` computes judge-vs-human agreement and writes
   `evals/results/<exp>/judge_agreement.json`.
   - It reports Cohen's κ and Scott's π with bootstrap CIs, with `u` labels left out.
   - The thresholds are: κ ≥ 0.7, accept; 0.6–0.7, accept with a README caveat; < 0.6, revise
     the judge rubric and label 20 fresh items.
5. Draw a second round with `uv run cardpilot eval h3-sample <exp> --n 20 --fresh`. It appends
   items that are not already in the queue, with `round` set to 2. To score that round only, run
   `cardpilot eval agreement <exp> --round 2`.

## `judge_calibration_queue.jsonl` (written by `h3-sample`)

There is one item per line, in labeling order. The queue is **blind**: it never contains the
arm, the qid, the system's citations or the judge's label.

| Field | Meaning |
|---|---|
| `item_key` | Opaque id `h3-<12 hex>`, from `sha256("<exp>\|<arm>\|<qid>")`. `agreement` recomputes it to join a label with its judgment |
| `exp` | Experiment name |
| `round` | Labeling round: 1 for the first sample, 2+ for fresh items after a rubric revision |
| `position` | Order within the round |
| `type` | Question type (T1, T4, T5) |
| `aspect` | `answer`: grade the whole answer. `explanation`: a T5 item whose value code already checked as correct, so grade only the explanation |
| `instructions` | Extra instruction to show with `explanation` items; otherwise null |
| `question`, `reference_answer`, `reference_value`, `reference_unanswerable` | The golden item |
| `system_answer`, `system_value`, `system_abstained` | The system's answer |
| `evidence_ids` | The gold evidence ids. Show the evidence on demand |
| `answer_sha256` | Hash of the judged content. If the answer changes after sampling, `agreement` drops that label as stale |
| `seed`, `sampled_at` | Provenance |

## `judge_calibration.jsonl` (written by the labeling app)

There is one decision per line. Relabeling adds a new line, and the latest `labeled_at` per
(`item_key`, `annotator`) wins.

```json
{"item_key": "h3-0123456789ab", "label": "c", "annotator": "annotator-1", "labeled_at": "2026-11-25T10:31:00+05:30", "exp": "e1", "round": 1, "note": null}
```

| Field | Required | Meaning |
|---|---|---|
| `item_key` | yes | From the queue |
| `label` | yes | `c` correct · `p` partially correct · `i` incorrect · `u` unsure (left out of κ) |
| `annotator` | yes | A short id (initials or `annotator-1`). If there are several, `agreement --annotator` picks one |
| `labeled_at` | yes | ISO 8601 timestamp with a timezone |
| `exp`, `round` | no | Copied from the queue, for convenience |
| `note` | no | Free text, e.g. why an item was `u` |

## Rubric

The rubric is the same for humans and for the judge. The judge's version is
`src/cardpilot/agent/prompts/judge_system.v1.md`.

| Label | Rule |
|---|---|
| `c` | Every key fact matches the reference: numbers within ±0.5%, the right entities, the right dates or rule version. Extra correct detail is fine; wording doesn't matter |
| `p` | Some key facts are right, but there's a material omission or a minor error |
| `i` | A key fact is wrong, it contradicts the reference, it invents a rule or fee, or it answers a different question |
| `u` | Unsure. It is left out of κ and discussed |

Abstentions:
- If the reference says the question is unanswerable, an explicit "I couldn't find that" is `c`.
- If the reference has an answer and the system abstains, the label is `i`.
- A hedged answer that is still right is `c`.

Grade against the reference, not your own knowledge, and don't reward fluent writing.

For `explanation` items, `c` means the governing rule or reason matches the reference. `p` means
it is incomplete or missing. `i` means it is wrong or invented.
