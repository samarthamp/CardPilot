---
description: >
  Per-step user prompt for the A9 ReAct agent's decide step; pair with react_system.v1.
  "question" is already PII-redacted; "cardholder" is yes/no; "tools" lists the actions offered
  at this step with one-line descriptions; "observations" holds the earlier steps and their tool
  results (results wrapped as <data> blocks, truncated to a budget); "step" and "max_steps" are
  integers rendered as text.
variables: [as_of, cardholder, max_steps, observations, question, step, tools]
---
Today's date: {{ as_of }}
Cardholder selected: {{ cardholder }}
Step {{ step }} of at most {{ max_steps }}.

Actions offered:
{{ tools }}

Question: {{ question }}

Observations so far:
{{ observations }}

Choose the next action.
