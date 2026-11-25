---
description: >
  Per-question user prompt for the answer-synthesis sub-step, shared by every arm. Pair it with
  synthesis_system.v1. "evidence" is the output of cardpilot.guardrails.wrap. Placeholder wording.
variables: [question, evidence]
---
Question:
{{ question }}

Evidence:
{{ evidence }}

Answer the question using only the evidence above.
