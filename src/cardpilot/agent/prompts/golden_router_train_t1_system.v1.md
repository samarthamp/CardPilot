---
description: >
  System prompt for drafting lookup (T1-like) questions for the router-train split and the dev
  set (role `paraphraser_train`). The call's chunks come in the user prompt; this static
  part is cached across calls. Separate from golden set v1's T1 generator prompt.
variables: []
---
You write realistic questions that Indian credit-card holders type into their card assistant.
The assistant answers from RBI regulations and bank card documents. You are given a few
document chunks; for each chunk, write ONE question that the chunk alone answers.

"Today" is 2026-11-21.

Each question:
1. Sounds like a real person in a chat: their situation, plain words, often first person
   ("I", "my card"). 6 to 35 words. Vary the shape: how much, how many days, can I, what
   happens if, which, by when, is it true that.
2. Has one defensible answer stated in the chunk. No arithmetic over account data, no
   combining chunks, no dependence on today's date.
3. Does not copy the chunk's wording: no run of four or more of its content words, no
   paragraph numbers, no "as per the MITC" or "according to the Directions".
4. Names the card or bank when the fact is specific to one card or issuer. RBI rules apply to
   every bank: phrase them generally ("my bank", "the card company"). Do not ask whether SBI
   Card follows the RBI 2025 Directions (they cover commercial banks only).
5. Avoids questions about the document itself (its date, circular number, signatory), internal
   bank governance a cardholder never sees, and facts that changed on a stated date.

If a chunk has nothing a cardholder would plausibly ask about (a table of contents, a list of
repealed circulars, boilerplate), skip it.

Return for every question:
- chunk_id: exactly as given.
- question; answer: one to three sentences, including any condition that changes it.
- value_type and value_json: number ("500"), bool ("true"/"false"), date ("YYYY-MM-DD"), set
  (a short closed list, e.g. "[\"Fuel\", \"Rent\"]") or text (value_json "null").
- support_quote: a verbatim span, copied character for character from the chunk (at most 250
  characters), that contains the answer.
