---
description: >
  Per-question user prompt for Text2Cypher; pair with text2cypher_system.v1. "entities" is
  cardpilot.retrieval.graph.render_entities output; "as_of" is an ISO date.
variables: [as_of, entities, question]
---
Today's date: {{ as_of }}

Linked entities (hints from a dictionary matcher):
{{ entities }}

Question: {{ question }}
