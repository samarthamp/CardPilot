"""Which statements carry an injected billing anomaly, and of which type.

A first, clean billing pass records which anomaly types each statement could carry (for
example, a late fee "despite on-time payment" needs a previous statement that was paid on
time). This module then picks ``round(anomaly_rate × statements)`` statements: an equal quota
per type, filled from the scarcest type first, at most one anomaly per card (so the card's
earlier statements, and therefore the eligibility, are unchanged by the injection). A type
that runs short passes its remaining quota on to the others.
"""

from __future__ import annotations

import numpy as np

from cardpilot.synth.rules import ANOMALY_TYPES


def select_injections(
    eligibility: list[list[frozenset[str]]], rate: float, rng: np.random.Generator
) -> tuple[dict[int, tuple[int, str]], dict[str, int]]:
    """Return {card index: (statement index, anomaly type)} and the count per type."""
    n_statements = sum(len(per_card) for per_card in eligibility)
    target = round(rate * n_statements)
    candidates: dict[str, list[tuple[int, int]]] = {t: [] for t in ANOMALY_TYPES}
    for uc, per_card in enumerate(eligibility):
        for k, types in enumerate(per_card):
            for kind in types:
                candidates[kind].append((uc, k))

    base, extra = divmod(target, len(ANOMALY_TYPES))
    quota = {t: base + (1 if i < extra else 0) for i, t in enumerate(ANOMALY_TYPES)}
    order = sorted(ANOMALY_TYPES, key=lambda t: (len(candidates[t]), ANOMALY_TYPES.index(t)))
    chosen: dict[int, tuple[int, str]] = {}
    counts = dict.fromkeys(ANOMALY_TYPES, 0)
    for position, kind in enumerate(order):
        pool = candidates[kind]
        for j in rng.permutation(len(pool)):
            if counts[kind] >= quota[kind]:
                break
            uc, k = pool[int(j)]
            if uc in chosen:
                continue
            chosen[uc] = (k, kind)
            counts[kind] += 1
        shortfall = quota[kind] - counts[kind]
        rest = order[position + 1 :]
        for i, other in enumerate(rest):
            quota[other] += shortfall // len(rest) + (1 if i < shortfall % len(rest) else 0)
    return chosen, counts
