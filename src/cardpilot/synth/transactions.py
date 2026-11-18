"""Card transactions: persona spend mix, seasonality, merchant loyalty, card choice, refunds.

Everything is columnar (numpy/pandas); no per-transaction Python objects are kept.

Spend: each user's ticket sizes are scaled so the expected spend over the window equals their
income-based target (``users.target_spend_paise``): category c's tickets are multiplied by
f**elasticity_c, with one f per user (everyday categories are inelastic, big-ticket ones fully
elastic). Purchase counts come from the persona mix.

Seasonality (documented in data/README.md), on counts:
- Festive season, 28 days before Diwali to 3 days after (Navratri, Dussehra, the big online
  sales): online shopping x1.7, jewellery x2 (x6 more on Dhanteras and the day either side),
  dining, grocery, travel and other retail up.
- Wedding seasons (15 Nov-15 Dec, 15 Jan-10 Mar): jewellery x2.5, hotels, flights, travel up;
  15 Apr-10 Jun: jewellery x1.6.
- Year-end holidays (20 Dec-2 Jan) and summer holidays (1 May-15 Jun): travel and
  international up.
- Salary days (1st-5th): grocery, shopping, bills up; month end slightly down.
- Weekends: dining, entertainment, food delivery, grocery up; weekday commuting up.
and on ticket sizes (``ticket_matrix``): three weeks before Diwali online shopping x1.5,
jewellery x1.4, other retail x1.3, travel up; wedding peaks (15 Nov-15 Dec, 20 Jan-28 Feb)
jewellery x1.5; year-end travel and dining slightly up.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from cardpilot.catalog.schema import CATEGORIES
from cardpilot.synth.merchants import CITIES, CITY_CODES, FX_BASE, Merchant
from cardpilot.synth.rules import CardRules
from cardpilot.synth.users import Population, persona

CAT_INDEX = {c: i for i, c in enumerate(CATEGORIES)}

# Median ticket (INR) and log-normal sigma per category, before persona and merchant scaling.
_TICKET: dict[str, tuple[float, float]] = {
    "dining": (700, 0.7),
    "food_delivery": (450, 0.5),
    "grocery": (1400, 0.7),
    "online_shopping": (1800, 0.9),
    "partner_merchant": (1000, 0.5),
    "travel": (450, 0.8),
    "airline": (6500, 0.5),
    "hotel": (7000, 0.6),
    "fuel": (1800, 0.5),
    "utilities": (1600, 0.6),
    "telecom": (450, 0.5),
    "entertainment": (600, 0.6),
    "insurance": (18000, 0.7),
    "rent": (25000, 0.3),
    "wallet": (2000, 0.6),
    "government": (4000, 1.0),
    "education": (15000, 1.0),
    "emi": (6000, 0.6),
    "jewellery": (45000, 0.9),
    "international": (6000, 1.0),
    "all_other": (900, 0.8),
}
# How strongly a category's ticket size follows the user's spend budget (1 = proportionally):
# everyday spends cost about the same for everyone, discretionary big tickets scale.
_ELASTICITY: dict[str, float] = {
    "food_delivery": 0.25, "dining": 0.4, "travel": 0.3, "telecom": 0.2, "entertainment": 0.25,
    "fuel": 0.4, "grocery": 0.5, "utilities": 0.5, "wallet": 0.6, "all_other": 0.7,
}  # fmt: skip
_VOLUME = 0.55  # scales every persona's purchase counts (about 120k transactions at default size)
_PLANS_INR = np.array([199, 249, 299, 349, 399, 479, 599, 719, 839, 999, 2999])
_WHOLE_RUPEE = {"insurance", "education", "emi", "government", "rent", "utilities", "wallet"}
_REFUND_PROB: dict[str, float] = {
    "online_shopping": 0.05,
    "airline": 0.06,
    "hotel": 0.05,
    "travel": 0.02,
    "entertainment": 0.02,
    "grocery": 0.01,
    "all_other": 0.01,
    "dining": 0.005,
    "food_delivery": 0.01,
    "jewellery": 0.01,
}

_DIWALI = {
    2023: date(2023, 11, 12),
    2024: date(2024, 11, 1),
    2025: date(2025, 10, 20),
    2026: date(2026, 11, 8),
    2027: date(2027, 10, 29),
    2028: date(2028, 10, 17),
}


def diwali(year: int) -> date:
    return _DIWALI.get(year, date(year, 10, 28))


def _in_any(day: date, windows: list[tuple[date, date]]) -> bool:
    return any(a <= day <= b for a, b in windows)


def season_matrix(days: list[date]) -> np.ndarray:
    """Multiplier per (day, category) on the expected purchase count."""
    m = np.ones((len(days), len(CATEGORIES)))
    c = CAT_INDEX
    for i, day in enumerate(days):
        years = (day.year - 1, day.year)
        festive = [(diwali(y) - timedelta(days=28), diwali(y) + timedelta(days=3)) for y in years]
        dhanteras = [(diwali(y) - timedelta(days=3), diwali(y) - timedelta(days=1)) for y in years]
        weddings = []
        for y in years:
            weddings += [
                (date(y, 11, 15), date(y, 12, 15)),
                (date(y, 1, 15), date(y, 3, 10)),
            ]
        late_weddings = [(date(y, 4, 15), date(y, 6, 10)) for y in years]
        if _in_any(day, festive):
            for cat, f in (
                ("online_shopping", 1.7),
                ("jewellery", 2.0),
                ("dining", 1.2),
                ("grocery", 1.2),
                ("travel", 1.3),
                ("all_other", 1.3),
                ("entertainment", 1.2),
            ):
                m[i, c[cat]] *= f
        if _in_any(day, dhanteras):
            m[i, c["jewellery"]] *= 6
        if _in_any(day, weddings):
            for cat, f in (
                ("jewellery", 2.5),
                ("hotel", 1.4),
                ("airline", 1.3),
                ("travel", 1.2),
                ("all_other", 1.2),
            ):
                m[i, c[cat]] *= f
        if _in_any(day, late_weddings):
            for cat, f in (("jewellery", 1.6), ("hotel", 1.15), ("all_other", 1.1)):
                m[i, c[cat]] *= f
        if (day.month == 12 and day.day >= 20) or (day.month == 1 and day.day <= 2):
            for cat, f in (
                ("dining", 1.4),
                ("entertainment", 1.4),
                ("hotel", 1.6),
                ("airline", 1.5),
                ("international", 1.6),
            ):
                m[i, c[cat]] *= f
        if (day.month == 5) or (day.month == 6 and day.day <= 15):
            for cat, f in (("airline", 1.25), ("hotel", 1.25), ("international", 1.2)):
                m[i, c[cat]] *= f
        if day.month in (7, 8):
            m[i, c["food_delivery"]] *= 1.15
        if day.day <= 5:
            m[i, :] *= 1.15
            for cat, f in (
                ("grocery", 1.3),
                ("online_shopping", 1.3),
                ("utilities", 2.0),
                ("telecom", 1.5),
                ("insurance", 1.5),
                ("education", 1.5),
                ("emi", 3.0),
            ):
                m[i, c[cat]] *= f
        elif day.day >= 25:
            m[i, :] *= 0.9
        if day.weekday() >= 5:
            m[i, :] *= 1.1
            for cat, f in (
                ("dining", 1.5),
                ("entertainment", 1.8),
                ("food_delivery", 1.2),
                ("grocery", 1.2),
                ("travel", 0.8),
            ):
                m[i, c[cat]] *= f
        else:
            m[i, c["travel"]] *= 1.1
    return m


def ticket_matrix(days: list[date]) -> np.ndarray:
    """Multiplier per (day, category) on ticket size: big-ticket festive buying (electronics,
    appliances, apparel, jewellery, travel home) in the three weeks before Diwali, smaller
    wedding-season and year-end bumps."""
    m = np.ones((len(days), len(CATEGORIES)))
    c = CAT_INDEX
    for i, day in enumerate(days):
        years = (day.year - 1, day.year)
        if _in_any(
            day, [(diwali(y) - timedelta(days=21), diwali(y) + timedelta(days=1)) for y in years]
        ):
            for cat, f in (
                ("online_shopping", 1.5),
                ("jewellery", 1.4),
                ("all_other", 1.3),
                ("airline", 1.15),
                ("travel", 1.15),
                ("hotel", 1.1),
                ("grocery", 1.1),
            ):
                m[i, c[cat]] *= f
        if _in_any(
            day,
            [(date(y, 11, 15), date(y, 12, 15)) for y in years]
            + [(date(y, 1, 20), date(y, 2, 28)) for y in years],
        ):
            for cat, f in (
                ("jewellery", 1.5),
                ("all_other", 1.2),
                ("hotel", 1.2),
                ("airline", 1.1),
            ):
                m[i, c[cat]] *= f
        if (day.month == 12 and day.day >= 20) or (day.month == 1 and day.day <= 2):
            for cat, f in (("airline", 1.15), ("hotel", 1.15), ("dining", 1.1)):
                m[i, c[cat]] *= f
    return m


def _hour_weights() -> dict[str, np.ndarray]:
    base = np.array(
        [
            0.2,
            0.1,
            0.05,
            0.05,
            0.05,
            0.1,
            0.4,
            0.8,
            1.2,
            1.5,
            1.6,
            1.6,
            1.6,
            1.5,
            1.4,
            1.4,
            1.5,
            1.7,
            1.9,
            2.0,
            1.8,
            1.4,
            0.9,
            0.5,
        ]
    )
    meals = np.array(
        [
            0.2,
            0.1,
            0.05,
            0.05,
            0.05,
            0.05,
            0.1,
            0.3,
            0.6,
            0.6,
            0.5,
            0.8,
            2.0,
            2.2,
            1.4,
            0.6,
            0.6,
            0.8,
            1.2,
            2.0,
            2.6,
            2.4,
            1.5,
            0.7,
        ]
    )
    out = {cat: base / base.sum() for cat in CATEGORIES}
    for cat in ("dining", "food_delivery"):
        out[cat] = meals / meals.sum()
    return out


def card_affinity(rules: CardRules, merchant: Merchant) -> float:
    """How strongly a cardholder prefers this card at this merchant (co-brands, bonuses)."""
    named = any(r.merchants and r.matches_brand(merchant.brand) for r in rules.reward_rules)
    weight = 1.0
    if named:
        weight *= 6.0
    elif any(
        not r.merchants and r.category == merchant.category and r.category != "all_other"
        for r in rules.reward_rules
    ):
        weight *= 2.5
    if merchant.category in rules.reward_exclusions and not named:
        weight *= 0.4
    if rules.segment == "premium-travel" and merchant.category in (
        "airline",
        "hotel",
        "international",
    ):
        weight *= 3.0
    if rules.segment == "fuel" and merchant.category == "fuel":
        weight *= 2.5
    return weight


def _fill(template: str, n4: int, n6: int, order: str, city: str) -> str:
    return template.format(n4=f"{n4:04d}", n6=f"{n6:06d}", ord=order, city=city)


_ALPHABET = np.array(list("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"))


def generate_transactions(
    rng: np.random.Generator,
    population: Population,
    merchants: list[Merchant],
    card_rules: dict[str, CardRules],
    start: date,
    end: date,
) -> pd.DataFrame:
    """Purchases and refunds for every card, sorted by (txn_at, card)."""
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    season = season_matrix(days)
    tickets = ticket_matrix(days)
    months = len(days) / 30.44
    elasticity = np.array([_ELASTICITY.get(c, 1.0) for c in CATEGORIES])
    mean_ticket = np.array(
        [_TICKET[c][0] * np.exp(_TICKET[c][1] ** 2 / 2) for c in CATEGORIES]
    )  # mean of the log-normal before merchant and user scaling
    hours = _hour_weights()
    epoch0 = np.datetime64(start.isoformat(), "s")

    n_cat = len(CATEGORIES)
    m_cat = np.array([CAT_INDEX[m.category] for m in merchants])
    m_weight = np.array([m.weight for m in merchants])
    m_scale = np.array([m.scale for m in merchants])
    by_cat: list[np.ndarray] = [np.flatnonzero(m_cat == k) for k in range(n_cat)]
    card_index = {cid: i for i, cid in enumerate(card_rules)}
    affinity = np.array(
        [[card_affinity(card_rules[cid], m) for m in merchants] for cid in card_rules]
    )

    users = population.users
    ucards = population.user_cards
    cards_of_user: list[np.ndarray] = [
        np.flatnonzero(ucards["user_idx"].to_numpy() == u) for u in range(len(users))
    ]
    opened_day = np.array([(d - start).days for d in ucards["opened_on"]])
    uc_card = np.array([card_index[c] for c in ucards["card_id"]])
    uc_weight = ucards["card_weight"].to_numpy(dtype=float)

    chunks: list[pd.DataFrame] = []
    for u in range(len(users)):
        row = users.iloc[u]
        prof = persona(str(row["persona"]))
        city = CITIES[int(row["city_idx"])]
        mix = np.array([prof.mix.get(cat, 0.0) for cat in CATEGORIES])
        mix = mix * float(row["activity"]) * prof.count_scale * _VOLUME
        lam = season * (mix / 30.44)[None, :]
        counts = rng.poisson(lam)
        day_idx, cat_idx = np.nonzero(counts)
        reps = counts[day_idx, cat_idx]
        t_day = np.repeat(day_idx, reps)
        t_cat = np.repeat(cat_idx, reps)

        # merchant: a per-user loyalty profile over the merchants available in their city
        t_merchant = np.empty(len(t_day), dtype=np.int64)
        merchant_scale = np.ones(n_cat)  # the user's expected merchant ticket scale
        for cat_k in np.flatnonzero(mix > 0):
            sel = np.flatnonzero(t_cat == cat_k)
            pool = by_cat[int(cat_k)]
            ok = [
                j
                for j in pool
                if (
                    merchants[j].is_online
                    and (not merchants[j].serves or city.name in merchants[j].serves)
                )
                or merchants[j].city == city.name
                or merchants[j].category in ("hotel", "international")
            ]
            cands = np.array(ok if ok else list(pool))
            pref = rng.dirichlet(m_weight[cands] * 1.5)
            merchant_scale[cat_k] = float(pref @ m_scale[cands])
            t_merchant[sel] = cands[rng.choice(len(cands), size=len(sel), p=pref)]
        # ticket factor f so the expected spend, sum_c E[count_c] E[ticket_c] f**e_c, matches
        # the user's income-based target (bisection on log f; spend rises with f)
        base_spend = lam.sum(axis=0) * mean_ticket * merchant_scale
        goal = float(row["target_spend_paise"]) / 100 * months
        lo, hi = -12.0, 6.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if float((base_spend * np.exp(mid * elasticity)).sum()) < goal:
                lo = mid
            else:
                hi = mid
        cat_factor = np.exp((lo + hi) / 2 * elasticity)

        # monthly rent on a fixed day, to one rent merchant
        if bool(row["rent_on_card"]):
            rent_pool = by_cat[CAT_INDEX["rent"]]
            rent_m = int(rent_pool[int(rng.integers(len(rent_pool)))])
            rent_days = [i for i, d in enumerate(days) if d.day == int(row["rent_day"])]
            t_day = np.concatenate([t_day, np.array(rent_days, dtype=np.int64)])
            t_cat = np.concatenate([t_cat, np.full(len(rent_days), CAT_INDEX["rent"])])
            t_merchant = np.concatenate([t_merchant, np.full(len(rent_days), rent_m)])
        n = len(t_day)
        if n == 0:
            continue

        # card: open cards only, weighted by rank and co-brand/bonus affinity
        ucs = cards_of_user[u]
        w = uc_weight[ucs][None, :] * affinity[uc_card[ucs]][:, t_merchant].T
        w = w * (opened_day[ucs][None, :] <= t_day[:, None])
        total = w.sum(axis=1)
        keep = total > 0
        w, t_day, t_cat, t_merchant = w[keep], t_day[keep], t_cat[keep], t_merchant[keep]
        n = len(t_day)
        if n == 0:
            continue
        cum = np.cumsum(w / w.sum(axis=1, keepdims=True), axis=1)
        pick = (rng.random(n)[:, None] > cum).sum(axis=1)
        t_uc = ucs[np.minimum(pick, len(ucs) - 1)]

        # amount
        medians = np.array([_TICKET[CATEGORIES[k]][0] for k in t_cat])
        sigmas = np.array([_TICKET[CATEGORIES[k]][1] for k in t_cat])
        scale = m_scale[t_merchant] * cat_factor[t_cat] * tickets[t_day, t_cat]
        rupees = medians * scale * np.exp(rng.normal(0.0, 1.0, n) * sigmas)
        rupees = np.maximum(rupees, 10.0)
        amount = np.rint(rupees * 100).astype(np.int64)
        for name, k in CAT_INDEX.items():
            sel = t_cat == k
            if not sel.any():
                continue
            if name in _WHOLE_RUPEE:
                amount[sel] = np.rint(rupees[sel]).astype(np.int64) * 100
            elif name == "fuel":
                hundreds = rng.random(int(sel.sum())) < 0.5
                whole = np.rint(rupees[sel]).astype(np.int64)
                whole = np.where(hundreds, np.maximum(100, np.rint(whole / 100) * 100), whole)
                amount[sel] = whole.astype(np.int64) * 100
            elif name == "telecom":
                plan = rng.random(int(sel.sum())) < 0.7
                prices = _PLANS_INR[rng.integers(len(_PLANS_INR), size=int(sel.sum()))]
                amount[sel] = np.where(plan, prices * 100, amount[sel])
        if bool(row["rent_on_card"]):
            amount[t_cat == CAT_INDEX["rent"]] = int(row["rent_paise"])

        # time of day
        seconds = np.empty(n, dtype=np.int64)
        for k in np.unique(t_cat):
            sel = np.flatnonzero(t_cat == k)
            hrs = rng.choice(24, size=len(sel), p=hours[CATEGORIES[int(k)]])
            seconds[sel] = hrs * 3600 + rng.integers(0, 3600, size=len(sel))
        ts = epoch0 + (t_day * 86400 + seconds).astype("timedelta64[s]")

        chunks.append(
            pd.DataFrame(
                {
                    "uc_idx": t_uc,
                    "merchant_idx": t_merchant,
                    "ts": ts,
                    "amount_paise": amount,
                    "day": t_day,
                    "user_city": city.code,
                }
            )
        )

    txns = pd.concat(chunks, ignore_index=True)
    txns = _add_international(rng, txns, merchants, start)
    txns = _add_refunds(rng, txns, merchants, m_cat)
    txns = _make_unique(txns)
    txns = _add_descriptors(rng, txns, merchants)
    # a refund's purchase, as a row position in the returned (time-sorted) frame
    position = {int(o): i for i, o in enumerate(txns["orig_pos"].to_numpy())}
    txns["refund_src"] = [position[int(o)] if o >= 0 else -1 for o in txns["refund_of"]]
    return txns.drop(columns=["day", "user_city", "orig_pos", "refund_of"])


def _add_international(
    rng: np.random.Generator, txns: pd.DataFrame, merchants: list[Merchant], start: date
) -> pd.DataFrame:
    currency = np.array([merchants[j].currency for j in txns["merchant_idx"]])
    is_intl = currency != "INR"
    orig = txns["amount_paise"].to_numpy().copy()  # minor units of the original currency
    amount = txns["amount_paise"].to_numpy().copy()
    if is_intl.any():
        idx = np.flatnonzero(is_intl)
        day = txns["day"].to_numpy()[idx]
        base = np.array([FX_BASE[c] for c in currency[idx]])
        rate = np.round(base * (1 + 0.015 * np.sin(2 * np.pi * day / 97.0)), 4)
        cents = np.maximum(1, np.rint(amount[idx] / base)).astype(np.int64)  # same INR size
        orig[idx] = cents
        amount[idx] = np.rint(cents * rate).astype(np.int64)
    online = np.array([merchants[j].is_online for j in txns["merchant_idx"]])
    contactless = (~online) & (amount <= 500000) & (rng.random(len(txns)) < 0.55)
    channel = np.where(online, "online", np.where(contactless, "contactless", "pos"))
    return txns.assign(
        amount_paise=amount,
        original_currency=currency,
        original_minor=orig,
        is_international=is_intl,
        channel=channel,
        is_refund=False,
        orig_pos=np.arange(len(txns)),
        refund_of=-1,
    )


def _add_refunds(
    rng: np.random.Generator, txns: pd.DataFrame, merchants: list[Merchant], m_cat: np.ndarray
) -> pd.DataFrame:
    cat_names = np.array(CATEGORIES)[m_cat[txns["merchant_idx"].to_numpy()]]
    prob = np.array([_REFUND_PROB.get(c, 0.0) for c in cat_names])
    chosen = np.flatnonzero((rng.random(len(txns)) < prob) & ~txns["is_international"].to_numpy())
    if len(chosen) == 0:
        return txns
    src = txns.iloc[chosen]
    full = rng.random(len(chosen)) < 0.7
    share = rng.uniform(0.2, 0.8, len(chosen))
    partial = np.maximum(1000, np.floor(src["amount_paise"].to_numpy() * share / 100) * 100)
    amount = np.where(full, src["amount_paise"].to_numpy(), partial).astype(np.int64)
    delay = rng.integers(2, 21, len(chosen)) * 86400 + rng.integers(-3600, 3600, len(chosen))
    refunds = src.assign(
        ts=src["ts"].to_numpy() + delay.astype("timedelta64[s]"),
        amount_paise=-amount,
        original_minor=-amount,
        is_refund=True,
        orig_pos=len(txns) + np.arange(len(chosen)),
        refund_of=src["orig_pos"].to_numpy(),
        channel=np.where(src["channel"].to_numpy() == "online", "online", "pos"),
    )
    return pd.concat([txns, refunds], ignore_index=True)


def _make_unique(txns: pd.DataFrame) -> pd.DataFrame:
    """No two transactions on a card share a timestamp, and no two purchases on a card at the
    same merchant for the same amount fall within 24 hours (that pattern is reserved for the
    injected ``duplicate_charge`` anomaly)."""
    txns = txns.sort_values(["uc_idx", "ts", "merchant_idx", "amount_paise"], kind="stable")
    txns = txns.reset_index(drop=True)
    for _ in range(100):
        same = (txns["uc_idx"].diff() == 0) & (txns["ts"].diff() <= pd.Timedelta(0))
        if not same.any():
            break
        prev = txns["ts"].shift(1)
        txns.loc[same, "ts"] = prev[same] + pd.Timedelta(seconds=1)
    for _ in range(100):
        purchases = txns[~txns["is_refund"]].sort_values(
            ["uc_idx", "merchant_idx", "amount_paise", "ts"], kind="stable"
        )
        key_same = (
            (purchases["uc_idx"].diff() == 0)
            & (purchases["merchant_idx"].diff() == 0)
            & (purchases["amount_paise"].diff() == 0)
            & (purchases["ts"].diff() < pd.Timedelta(days=1))
        )
        if not key_same.any():
            break
        bump = purchases.index[key_same.to_numpy()]
        txns.loc[bump, "amount_paise"] += 100
        intl = txns.loc[bump, "is_international"].to_numpy()
        txns.loc[bump[~intl], "original_minor"] = txns.loc[bump[~intl], "amount_paise"]
        txns.loc[bump[intl], "original_minor"] += 1
    return txns.sort_values(["ts", "uc_idx"], kind="stable").reset_index(drop=True)


def _add_descriptors(
    rng: np.random.Generator, txns: pd.DataFrame, merchants: list[Merchant]
) -> pd.DataFrame:
    n = len(txns)
    n4 = rng.integers(0, 10000, n)
    n6 = rng.integers(0, 1_000_000, n)
    codes = _ALPHABET[rng.integers(len(_ALPHABET), size=(n, 8))]
    pick = rng.integers(0, 1 << 30, n)
    descriptors: list[str] = []
    m_idx = txns["merchant_idx"].to_numpy()
    city = txns["user_city"].to_numpy()
    for i in range(n):
        m = merchants[int(m_idx[i])]
        template = m.descriptors[int(pick[i]) % len(m.descriptors)]
        code = CITY_CODES.get(m.city or "", str(city[i]))
        descriptors.append(_fill(template, int(n4[i]), int(n6[i]), "".join(codes[i]), code))
    out = txns.assign(descriptor=descriptors)
    # a refund carries its purchase's descriptor
    refunds = np.flatnonzero(out["is_refund"].to_numpy())
    if len(refunds):
        lookup = {int(o): i for i, o in enumerate(out["orig_pos"].to_numpy())}
        sources = out["refund_of"].to_numpy()[refunds]
        out.loc[out.index[refunds], "descriptor"] = [descriptors[lookup[int(o)]] for o in sources]
    return out
