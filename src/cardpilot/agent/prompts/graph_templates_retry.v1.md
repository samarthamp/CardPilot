---
description: >
  Retry prompt for graph template selection after the previous choice failed validation or
  execution; pair with graph_templates_system.v1. "previous" is the earlier structured output
  as JSON, "error" the validation or execution message.
variables: [as_of, entities, error, previous, question]
---
Today's date: {{ as_of }}

Linked entities:
{{ entities }}

Question: {{ question }}

Your previous choice:
{{ previous }}

was rejected with this error:
{{ error }}

Choose again: correct the parameters, pick a different template, or answer "none".
