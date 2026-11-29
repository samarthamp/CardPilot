---
description: User prompt for one T2/T3/T5 paraphrase batch. One rewrite per item, by id.
variables: [qtype, items]
---
Rewrite each {{ qtype }} question. Return one rewrite per item, using the item's id.

{{ items }}
