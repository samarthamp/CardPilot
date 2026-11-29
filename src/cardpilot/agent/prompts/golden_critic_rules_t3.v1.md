---
description: Critic rules for T3 aggregation items (templated, computed gold), inserted into golden_critic_system.
variables: []
---
Question type T3 (aggregation): a number (or the top category) computed over the cardholder's
own transactions or statement lines, answered with SQL. The gold was computed by hand-written
SQL on the warehouse (shown in `computation`); you see the template text the question was
paraphrased from. Reject:
- WRONG_ANSWER when the paraphrase changes what the SQL computes: a different period, month or
  quarter, a different card or category, "net" became "gross" (or the reverse), GST was added
  to or dropped from a fee total, a count became an amount, or an average's months changed.
- AMBIGUOUS when the question can reasonably be read to cover different transactions than the
  SQL does (e.g. the category word is much broader or narrower than the category the SQL
  filters on, or the period is not clear), and the template text does not settle it.
- UNREALISTIC when no cardholder would ask it about their own spending.
- WRONG_TYPE when no aggregation is needed (a single-record lookup).
- DUPLICATE when it is near-identical to another item in the batch.
