---
description: >
  Retry prompt for Text2Cypher after the previous query failed validation, EXPLAIN or
  execution; pair with text2cypher_system.v1.
variables: [as_of, entities, error, previous, question]
---
Today's date: {{ as_of }}

Linked entities (hints from a dictionary matcher):
{{ entities }}

Question: {{ question }}

Your previous query:
```cypher
{{ previous }}
```
was rejected with this error:
{{ error }}

Write a corrected query.
