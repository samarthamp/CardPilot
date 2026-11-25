---
description: >
  Per-question user prompt for the answer-synthesis sub-step, shared by every arm. Pair it with
  synthesis_system.v2. "evidence" is cardpilot.guardrails.wrap.wrap_evidence output (preamble and
  <data> blocks); "question" is already PII-redacted; "as_of" is an ISO date.
variables: [as_of, evidence, question]
---
Today's date: {{ as_of }}

{{ evidence }}

Question: {{ question }}
