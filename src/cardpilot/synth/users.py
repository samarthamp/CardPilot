"""Personas, synthetic users and the cards they hold.

Personas drive income, card count, card choice (by the catalog's ``segment``), spend mix and
payment habit. Names come from hand-written lists, not Faker, so contents do not change when a
library updates.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from cardpilot.synth.merchants import CITIES
from cardpilot.synth.rules import CardRules

PERSONAS: tuple[str, ...] = (
    "student",
    "salaried",
    "frequent_traveller",
    "family",
    "small_business",
)
PERSONA_SHARE = np.array([0.15, 0.40, 0.12, 0.23, 0.10])

PAYMENT_HABITS: tuple[str, ...] = ("full", "full_grace", "partial", "minimum", "late")
# full: pays the total by the due date. full_grace: like full, but sometimes 1-3 days after the
# due date (inside the RBI grace period). partial: between the minimum and the total.
# minimum: pays the minimum due. late: often pays after the grace period, or skips a month.


@dataclass(frozen=True)
class Persona:
    income_median: float  # monthly, INR
    income_sigma: float
    ages: tuple[int, int]
    n_cards: tuple[float, float, float]  # P(1, 2, 3 cards)
    segments: dict[str, float]  # card-choice weight per catalog segment
    habits: tuple[float, float, float, float, float]  # over PAYMENT_HABITS
    rent_on_card: float  # share who pay rent by card every month
    mix: dict[str, float]  # expected purchases per month by category (before _VOLUME)
    card_share: float  # median share of monthly income spent on cards (rent excluded)
    count_scale: float = 1.0  # multiplies every count in ``mix``


_PERSONAS: dict[str, Persona] = {
    "student": Persona(
        18000,
        0.35,
        (18, 24),
        (0.8, 0.2, 0.0),
        {
            "entry": 4,
            "entry-online": 3,
            "cashback": 2,
            "cobrand-food": 2.5,
            "cobrand-shopping": 2,
            "fuel": 0.5,
            "premium-travel": 0.1,
        },
        (0.50, 0.15, 0.10, 0.15, 0.10),
        0.03,
        {
            "dining": 3,
            "food_delivery": 5,
            "grocery": 1.5,
            "online_shopping": 3,
            "travel": 3.5,
            "airline": 0.05,
            "hotel": 0.03,
            "fuel": 0.5,
            "utilities": 0.2,
            "telecom": 1,
            "entertainment": 1.5,
            "insurance": 0.01,
            "wallet": 0.3,
            "government": 0.02,
            "education": 0.15,
            "emi": 0.05,
            "jewellery": 0.01,
            "international": 0.15,
            "all_other": 1,
        },
        0.21,
        0.4,
    ),
    "salaried": Persona(
        90000,
        0.4,
        (23, 45),
        (0.4, 0.4, 0.2),
        {
            "entry": 2,
            "entry-online": 2,
            "cashback": 3,
            "cobrand-food": 2,
            "cobrand-shopping": 3,
            "fuel": 1.5,
            "premium-travel": 1,
        },
        (0.60, 0.15, 0.10, 0.08, 0.07),
        0.15,
        {
            "dining": 4,
            "food_delivery": 5,
            "grocery": 4,
            "online_shopping": 4,
            "travel": 4,
            "airline": 0.25,
            "hotel": 0.12,
            "fuel": 2.5,
            "utilities": 2,
            "telecom": 1.2,
            "entertainment": 1.5,
            "insurance": 0.1,
            "wallet": 0.3,
            "government": 0.08,
            "education": 0.05,
            "emi": 0.1,
            "jewellery": 0.04,
            "international": 0.35,
            "all_other": 2.5,
        },
        0.29,
    ),
    "frequent_traveller": Persona(
        250000,
        0.4,
        (28, 55),
        (0.2, 0.5, 0.3),
        {
            "premium-travel": 6,
            "cashback": 2,
            "cobrand-shopping": 1.5,
            "fuel": 1,
            "entry": 0.5,
            "entry-online": 0.5,
            "cobrand-food": 1,
        },
        (0.80, 0.10, 0.05, 0.02, 0.03),
        0.10,
        {
            "dining": 6,
            "food_delivery": 3,
            "grocery": 2.5,
            "online_shopping": 4,
            "travel": 7,
            "airline": 2,
            "hotel": 1.3,
            "fuel": 2,
            "utilities": 1.8,
            "telecom": 1.2,
            "entertainment": 1.5,
            "insurance": 0.12,
            "wallet": 0.1,
            "government": 0.1,
            "education": 0.03,
            "emi": 0.05,
            "jewellery": 0.05,
            "international": 3.0,
            "all_other": 2,
        },
        0.34,
    ),
    "family": Persona(
        140000,
        0.4,
        (30, 55),
        (0.35, 0.45, 0.2),
        {
            "cobrand-shopping": 3,
            "cashback": 3,
            "fuel": 2.5,
            "entry": 1.5,
            "cobrand-food": 1.5,
            "entry-online": 1,
            "premium-travel": 1,
        },
        (0.55, 0.15, 0.13, 0.10, 0.07),
        0.12,
        {
            "dining": 3.5,
            "food_delivery": 4,
            "grocery": 9,
            "online_shopping": 6,
            "travel": 3,
            "airline": 0.25,
            "hotel": 0.15,
            "fuel": 4,
            "utilities": 3,
            "telecom": 2,
            "entertainment": 2,
            "insurance": 0.2,
            "wallet": 0.2,
            "government": 0.1,
            "education": 0.3,
            "emi": 0.25,
            "jewellery": 0.1,
            "international": 0.3,
            "all_other": 4,
        },
        0.29,
        0.8,
    ),
    "small_business": Persona(
        180000,
        0.5,
        (28, 60),
        (0.25, 0.45, 0.3),
        {
            "premium-travel": 3,
            "cashback": 3,
            "fuel": 2,
            "cobrand-shopping": 2,
            "entry": 1,
            "entry-online": 1,
            "cobrand-food": 1,
        },
        (0.45, 0.15, 0.20, 0.10, 0.10),
        0.10,
        {
            "dining": 5,
            "food_delivery": 3,
            "grocery": 4,
            "online_shopping": 6,
            "travel": 5,
            "airline": 0.8,
            "hotel": 0.5,
            "fuel": 5,
            "utilities": 3,
            "telecom": 2,
            "entertainment": 1,
            "insurance": 0.25,
            "wallet": 0.5,
            "government": 0.5,
            "education": 0.05,
            "emi": 0.3,
            "jewellery": 0.08,
            "international": 0.8,
            "all_other": 3,
        },
        0.34,
    ),
}


def persona(name: str) -> Persona:
    return _PERSONAS[name]


_FIRST = (
    "Aarav",
    "Aditi",
    "Akash",
    "Ananya",
    "Arjun",
    "Bhavna",
    "Chetan",
    "Deepa",
    "Divya",
    "Farhan",
    "Gaurav",
    "Harini",
    "Ishaan",
    "Jyoti",
    "Karan",
    "Kavya",
    "Lakshmi",
    "Manish",
    "Meera",
    "Mohit",
    "Naveen",
    "Neha",
    "Nikhil",
    "Pooja",
    "Pranav",
    "Priya",
    "Rahul",
    "Ramesh",
    "Riya",
    "Rohan",
    "Sahil",
    "Sameer",
    "Sana",
    "Sanjay",
    "Shreya",
    "Siddharth",
    "Sneha",
    "Suresh",
    "Tanvi",
    "Tarun",
    "Uma",
    "Varun",
    "Vidya",
    "Vikram",
    "Yash",
    "Zoya",
    "Abhishek",
    "Anjali",
    "Deepak",
    "Fatima",
    "Gopal",
    "Imran",
    "Kiran",
    "Madhavi",
    "Nandini",
    "Omkar",
    "Pallavi",
    "Rajesh",
    "Swati",
    "Vinod",
)
_LAST = (
    "Sharma",
    "Verma",
    "Iyer",
    "Reddy",
    "Nair",
    "Menon",
    "Patel",
    "Shah",
    "Gupta",
    "Agarwal",
    "Mehta",
    "Kulkarni",
    "Deshpande",
    "Joshi",
    "Rao",
    "Naidu",
    "Pillai",
    "Banerjee",
    "Chatterjee",
    "Das",
    "Mukherjee",
    "Singh",
    "Chauhan",
    "Yadav",
    "Khan",
    "Qureshi",
    "Fernandes",
    "D'Souza",
    "Gowda",
    "Hegde",
    "Shetty",
    "Bhat",
    "Kapoor",
    "Malhotra",
    "Bansal",
    "Jain",
    "Saxena",
    "Tiwari",
    "Mishra",
    "Pandey",
    "Kaur",
    "Gill",
    "Ansari",
    "Krishnan",
    "Subramanian",
)


@dataclass(frozen=True)
class Population:
    users: pd.DataFrame  # warehouse columns + persona_idx, city_idx, target_spend_paise, rent_*
    user_cards: pd.DataFrame  # warehouse columns + user_idx, card_weight


def generate_population(
    rng: np.random.Generator,
    n_users: int,
    start: date,
    card_rules: dict[str, CardRules],
) -> Population:
    card_ids = list(card_rules)
    segments = [card_rules[c].segment for c in card_ids]
    city_weights = np.array([c.weight for c in CITIES], dtype=float)
    city_weights /= city_weights.sum()

    user_rows: list[dict[str, object]] = []
    card_rows: list[dict[str, object]] = []
    for u in range(n_users):
        p_idx = int(rng.choice(len(PERSONAS), p=PERSONA_SHARE))
        p_name = PERSONAS[p_idx]
        prof = _PERSONAS[p_name]
        city_idx = int(rng.choice(len(CITIES), p=city_weights))
        city = CITIES[city_idx]
        tier_factor = {1: 1.0, 2: 0.8, 3: 0.65}[city.tier]
        income = float(prof.income_median * tier_factor * rng.lognormal(0.0, prof.income_sigma))
        income_inr = int(round(income / 500.0) * 500)
        age = int(rng.integers(prof.ages[0], prof.ages[1] + 1))
        name = f"{_FIRST[int(rng.integers(len(_FIRST)))]} {_LAST[int(rng.integers(len(_LAST)))]}"
        # card spend target (excluding rent): a persona share of income with per-user variance
        share = prof.card_share * float(rng.lognormal(0.0, 0.3))
        target_paise = int(income * min(share, 0.9) * 100)
        activity = float(rng.lognormal(0.0, 0.3))
        rent_card = bool(rng.random() < prof.rent_on_card)
        rent_inr = int(round(income * float(rng.uniform(0.18, 0.32)) / 500.0) * 500)
        rent_day = int(rng.integers(1, 6))

        n_cards = int(rng.choice(3, p=np.array(prof.n_cards))) + 1
        weights = np.array([prof.segments.get(s, 0.2) for s in segments], dtype=float)
        weights /= weights.sum()
        chosen = rng.choice(len(card_ids), size=n_cards, replace=False, p=weights)
        habit_idx = int(rng.choice(len(PAYMENT_HABITS), p=np.array(prof.habits)))
        opened: list[date] = []
        for rank, c_idx in enumerate(chosen):
            before_window = rng.random() < (0.95 if rank == 0 else 0.8)
            if before_window:
                opened_on = start - timedelta(days=int(rng.integers(30, 5 * 365)))
            else:
                opened_on = start + timedelta(days=int(rng.integers(0, 150)))
            opened.append(opened_on)
            limit = income * float(rng.uniform(2.0, 3.0))
            if segments[int(c_idx)] == "premium-travel":
                limit *= 1.25
            limit_inr = int(min(1_500_000, max(25_000, round(limit / 5000.0) * 5000)))
            # Most cards share the holder's habit; a few are handled differently.
            card_habit = (
                habit_idx
                if rng.random() < 0.85
                else int(rng.choice(len(PAYMENT_HABITS), p=np.array(prof.habits)))
            )
            card_rows.append(
                {
                    "user_idx": u,
                    "card_id": card_ids[int(c_idx)],
                    "last4": f"{int(rng.integers(0, 10000)):04d}",
                    "opened_on": opened_on,
                    "credit_limit_paise": limit_inr * 100,
                    "billing_day": int(rng.integers(1, 29)),
                    "payment_due_days": card_rules[card_ids[int(c_idx)]].payment_due_days,
                    "payment_habit": PAYMENT_HABITS[card_habit],
                    "card_weight": (1.0, 0.6, 0.4)[rank],
                }
            )
        user_rows.append(
            {
                "name": name,
                "city": city.name,
                "city_tier": city.tier,
                "age": age,
                "persona": p_name,
                "monthly_income_paise": income_inr * 100,
                "joined_on": min(opened) - timedelta(days=int(rng.integers(0, 60))),
                "persona_idx": p_idx,
                "city_idx": city_idx,
                "target_spend_paise": target_paise,
                "activity": activity,
                "rent_on_card": rent_card,
                "rent_paise": rent_inr * 100,
                "rent_day": rent_day,
            }
        )
    users = pd.DataFrame(user_rows)
    users.insert(0, "user_id", [f"u{i + 1:0{max(4, len(str(n_users)))}d}" for i in range(n_users)])
    user_cards = pd.DataFrame(card_rows)
    width = max(5, len(str(len(user_cards))))
    user_cards.insert(0, "user_card_id", [f"uc{i + 1:0{width}d}" for i in range(len(user_cards))])
    user_cards.insert(1, "user_id", users["user_id"].to_numpy()[user_cards["user_idx"].to_numpy()])
    return Population(users=users, user_cards=user_cards)
