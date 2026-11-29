---
description: Critic rules for T4 temporal items, inserted into golden_critic_system.
variables: []
---
Question type T4 (temporal). The correct answer must depend on a date or on which version of a
rule or term applies: what applied at a given time, what changes (or changed) and when, or
whether a change is in force on a given date. An item whose answer is the same whatever the
date is WRONG_TYPE. Check every date against the versions shown in the context (their
in-force periods), "today" (2026-11-21) and as_of_date (the date the question is implicitly
about). Check both quotes against the version texts. The 2025 Directions apply to commercial
banks only (HDFC Bank, ICICI Bank and Axis Bank are commercial banks; SBI Card is an NBFC, to
which the 2022 Master Direction's NBFC provisions applied), so a regulation-change question
about SBI Card is AMBIGUOUS or WRONG_ANSWER unless the answer handles that. When the 2025
version merely renumbers or rewords a clause, the substance did not change: a reference answer
that claims a substantive change there is WRONG_ANSWER.
