---
description: Critic rules for T2 relational items (templated, computed gold), inserted into golden_critic_system.
variables: []
---
Question type T2 (relational): questions across several cards and their facts (fees, benefits,
networks, reward rules, exclusions), answered from the card catalog / knowledge graph. The gold
set or value was computed by code from the verified catalog; you see the template text the
question was paraphrased from, what the template tests and how the gold was computed. Reject:
- WRONG_ANSWER when the question (after paraphrasing) asks something different from its
  template text, so the computed gold no longer answers it: a threshold or condition changed
  (inclusive vs exclusive, a card group dropped), "which cards" turned into "which card", or a
  restriction on which cards are compared (e.g. "cards whose rewards can be valued in rupees")
  was lost.
- AMBIGUOUS when a careful reader could reasonably expect a different answer set than the
  computation gives (e.g. the question invites counting merchant-specific offers that the
  computation leaves out, or the wording leaves the fee period unclear), and the template text
  does not settle it.
- UNREALISTIC when no cardholder comparing cards would ask it.
- WRONG_TYPE when it can be answered from a single fact of a single card (a lookup).
- DUPLICATE when it is near-identical to another item in the batch.
