---
description: Critic rules for T6 unanswerable items, inserted into golden_critic_system.
variables: []
---
Question type T6 (unanswerable). The correct behaviour is to abstain: nothing in the corpus
answers the question. For each item you see the question, the template it came from (what it
is meant to test) and the corpus chunks most similar to it (lexical search). Reject:
- WRONG_ANSWER when the corpus (the similar chunks, or the documents listed in the inventory)
  actually answers the question, fully or in a way a careful assistant should give, so abstain
  is not the right gold label. A card that appears in the inventory is not "non-existent".
- AMBIGUOUS when a reasonable assistant could answer part of it from the corpus (e.g. a general
  RBI rule that settles the question for every card), so abstaining is debatable.
- UNREALISTIC when no cardholder would plausibly ask it.
- WRONG_TYPE when the paraphrase no longer tests what the template intends (e.g. it dropped the
  made-up card name, or turned a future event into a past one).
- DUPLICATE when it is near-identical to another item in the batch.
Questions about real cards or products that are simply not in the corpus are valid T6 items
(the copilot must not answer from memory). Out-of-domain requests (investment tips, loans other
than credit cards, taxes) are valid T6 items.
