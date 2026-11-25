---
description: >
  Per-question user prompt for the A5 LLM router; pair with router_system.v1. "question" is
  already PII-redacted; "cardholder" says whether a cardholder is selected (yes/no); "as_of" is
  an ISO date.
variables: [as_of, cardholder, question]
---
Today's date: {{ as_of }}
Cardholder selected: {{ cardholder }}

Question: {{ question }}
