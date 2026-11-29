---
description: Critic rules for T1 lookup items, inserted into golden_critic_system.
variables: []
---
Question type T1 (lookup). Each item must be answerable from ONE chunk (its chunk_id, shown in
the context below) without combining facts from other chunks, computing over data or knowing
the date. The support_quote must be a verbatim span of that chunk that contains the answer.
Check that a card- or issuer-specific question names the card or issuer, and that a question
about RBI rules does not depend on which bank issued the card. A question whose answer changed
on a stated date (a revision notice) is WRONG_TYPE (that is a temporal question). Numbers,
dates and sets in "value" must match the chunk exactly; free-text answers have value null.
