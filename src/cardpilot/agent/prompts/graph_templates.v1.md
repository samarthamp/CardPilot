---
description: >
  Per-question user prompt for graph template selection; pair with graph_templates_system.v1.
  "entities" is cardpilot.retrieval.graph.render_entities output; "as_of" is an ISO date.
variables: [as_of, entities, question]
---
Today's date: {{ as_of }}

Linked entities:
{{ entities }}

Question: {{ question }}
