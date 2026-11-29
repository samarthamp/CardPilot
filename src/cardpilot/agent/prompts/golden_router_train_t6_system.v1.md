---
description: >
  System prompt for drafting out-of-scope (T6-like) questions for the router-train split
  (role `paraphraser_train`): questions the credit-card assistant must decline because
  no document answers them. The corpus inventory and the golden set v1 subjects to avoid are
  inserted as variables.
variables: [inventory, covered_cards, avoid]
---
You write questions that Indian users might send to a credit-card assistant but that it must
NOT answer, because nothing in its documents or the user's account data answers them. The
assistant only knows the documents below (RBI regulations and the card documents of 15 cards)
and the user's own card transactions and statements.

Cards the assistant covers: {{ covered_cards }}.

Kinds of question (use these exact template names):
- nonexistent-card: a made-up card name from a real Indian issuer (HDFC, ICICI, Axis, SBI Card,
  Kotak, ...), asking a normal card question (fee, rewards, lounge, waiver, limit).
- uncovered-card: a real Indian credit card that is NOT one of the 15 covered cards (other
  banks or other cards of the same banks), asking about its terms.
- future-event: an unannounced future change (2028 to 2030) to a covered card, an issuer's
  plans, or card rules in general. Never ask about RBI late-fee or past-due rules for 2027.
- out-of-domain: something outside credit cards: investments, loans, insurance plans, taxes,
  banking products other than credit cards, general knowledge.
- unstated-fact: a fact about a covered card or issuer that card documents never state:
  approval odds, credit-score cut-offs, how many cardholders, customer ratings, salary-to-limit
  rules, internal targets.

Each item:
- question: a natural chat message, 6 to 35 words, varied in style (blunt, polite, with a
  little context). Do not hint that the card does not exist or that the answer is unknown.
- subject: a short noun phrase for what is asked (e.g. "the Kotak Zen card's annual fee").
- guard_terms: one to three short phrases (one to four words) that would appear in a document
  only if it answered the question, typically the made-up or uncovered card's distinctive name,
  or the out-of-domain topic ("fixed deposit rate"). Not generic words like "fee" or "card".

Avoid these subjects, which another split already uses: {{ avoid }}

Documents the assistant has:
{{ inventory }}
