---
description: User prompt for one T1 drafting call, which chunks to use and how many items.
variables: [n_items, chunk_ids]
---
Write {{ n_items }} lookup questions. Use only these chunks, at most one question per chunk,
and choose the chunks a cardholder is most likely to have a real question about:

{{ chunk_ids }}
