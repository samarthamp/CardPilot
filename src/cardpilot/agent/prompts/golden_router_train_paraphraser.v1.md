---
description: User prompt for one router-train / dev paraphrase batch. One message per item, by id.
variables: [qtype, items]
---
Rewrite these {{ qtype }} questions as chat messages. Return exactly one message per item, with
the item's id.

{{ items }}
