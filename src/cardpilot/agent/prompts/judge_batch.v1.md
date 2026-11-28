---
description: >
  User prompt for one judge batch. `items` is a JSON list of opaque-keyed items in a
  seeded random order; `note` is empty except on the single retry after an invalid reply.
variables: [batch_id, n_items, items, note]
---
Batch {{ batch_id }}: grade these {{ n_items }} items. Return one judgment per key.

{{ items }}
{{ note }}
