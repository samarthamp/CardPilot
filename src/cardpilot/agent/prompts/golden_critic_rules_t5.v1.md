---
description: Critic rules for T5 compositional items (templated, computed gold), inserted into golden_critic_system.
variables: []
---
Question type T5 (compositional): questions that need the cardholder's records (SQL) together
with card rules (graph) and, for charge verdicts, the RBI rule in force. Verdict items ask
whether one charge on one statement was correct (gold: true when the charge was correct, false
when it was not) or what it should have been; what-if items ask which of the cardholder's cards
would have earned the most, or how much one card would have earned, on a slice of their spend
under a stated reading. The gold was computed by code (shown in `computation`). Reject:
- WRONG_ANSWER when the paraphrase changes what is asked: a different statement, date, card,
  charge, period or category; the polarity of a yes/no question flips ("was it correct?" vs
  "was it wrong?"); or the what-if reading changed (e.g. "if all of that spend had been on
  that card" became "with the cards I actually used").
- AMBIGUOUS when the question does not identify the charge or the slice of spend uniquely, or
  when a what-if leaves its reading open.
- UNREALISTIC when no cardholder would ask it.
- WRONG_TYPE when one store alone answers it (e.g. a pure fee lookup, or a pure spend total).
- DUPLICATE when it is near-identical to another item in the batch.
Items about SBI Card charges must not ask about RBI compliance (SBI Card is an NBFC); reject
such an item as WRONG_TYPE.
