"""The catalog alias map for deterministic scoring.

Gold values for cards and spend categories are catalog ids (``hdfc-swiggy``, ``grocery``), but
systems answer with display names ("Swiggy HDFC Bank Credit Card", "groceries").
:func:`build_alias_map` builds a :class:`~cardpilot.evaluation.metrics.AliasMap` that sends every
accepted form to its id; the set and categorical scorers apply it to gold and prediction alike.

Sources, all versioned:

* ``data/catalog/target_cards.yaml``: each card's full name and issuer;
* ``evaluation/golden/templated.SHORT_NAMES``: the short names the questions use;
* ``aliases.yaml`` (next to this module): extra card forms (issuer + product, co-brand
  orderings, common spellings), category display names and synonyms, and ``reserved`` forms that
  must stay themselves (merchants such as a bare "Swiggy", generic words). Its header comment
  states the expansion rules and the policy for synonyms.

Any form claimed by two ids, or claimed by an id and listed as reserved, is an error naming both
claimants; collisions are resolved in the YAML, never by order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, Final

import yaml

from cardpilot.catalog.schema import CATEGORIES, TARGET_CARDS

from .metrics import AliasMap, normalize_text

ALIASES_PATH: Final = Path(__file__).with_name("aliases.yaml")

# Issuers whose names take "Bank" ("HDFC Millennia" = "HDFC Bank Millennia").
BANK_ISSUERS: Final[dict[str, str]] = {"hdfc": "HDFC", "icici": "ICICI", "axis": "Axis"}
CARD_SUFFIXES: Final = ("", " card", " credit card")
CATEGORY_SUFFIXES: Final = ("", " spends", " spend", " spending", " category")

_CARD_SUFFIX: Final = re.compile(r"\s+(?:credit\s+)?card\s*$", re.IGNORECASE)
_BANK: Final = re.compile(r"\bbank\b", re.IGNORECASE)


class AliasDataError(ValueError):
    """The alias data is inconsistent (unknown id, collision, malformed YAML)."""


def card_base(name: str) -> str:
    """A card name without a trailing "Card" / "Credit Card" or any "Bank"."""
    base = _CARD_SUFFIX.sub("", name.strip())
    return " ".join(_BANK.sub(" ", base).split())


def card_forms(name: str, issuer: str | None = None, *, bare: bool = True) -> set[str]:
    """``name``'s base, with and without " card" / " credit card", plain and (for a bank issuer)
    with "<issuer> Bank". ``bare=False`` leaves out the form without a card suffix."""
    base = card_base(name)
    bases = {base}
    token = BANK_ISSUERS.get(issuer or "")
    if token is not None:
        banked = re.sub(rf"\b{re.escape(token)}\b", f"{token} Bank", base, count=1, flags=re.I)
        bases.add(banked)
    suffixes = CARD_SUFFIXES if bare else CARD_SUFFIXES[1:]
    return {b + s for b in bases for s in suffixes if b}


def category_forms(name: str) -> set[str]:
    return {name + s for s in CATEGORY_SUFFIXES}


def load_alias_data(path: Path = ALIASES_PATH) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"cards", "categories", "reserved"}:
        raise AliasDataError(f"{path}: expected exactly the keys cards, categories, reserved")
    return data


def _strings(value: Any, where: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise AliasDataError(f"{where}: expected a list of non-empty strings")
    return list(value)


def alias_table(
    *,
    aliases_path: Path = ALIASES_PATH,
    catalog_path: Path = TARGET_CARDS,
    short_names: Mapping[str, str] | None = None,
) -> dict[str, list[str]]:
    """``{canonical id: [surface forms…]}`` ready for :class:`AliasMap` (reserved forms map to
    themselves, with no aliases). Raises :class:`AliasDataError` on an unknown id or a
    collision."""
    if short_names is None:
        from cardpilot.evaluation.golden.templated import SHORT_NAMES

        short_names = SHORT_NAMES
    data = load_alias_data(aliases_path)
    catalog = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
    cards: dict[str, dict[str, Any]] = {str(c["card_id"]): c for c in catalog}

    yaml_cards = data["cards"] or {}
    unknown = set(yaml_cards) - set(cards)
    if unknown:
        raise AliasDataError(f"aliases.yaml: card ids not in the catalog: {sorted(unknown)}")
    yaml_cats = data["categories"] or {}
    if set(yaml_cats) != set(CATEGORIES):
        raise AliasDataError(
            "aliases.yaml: categories must be exactly catalog.schema.CATEGORIES; "
            f"missing {sorted(set(CATEGORIES) - set(yaml_cats))}, "
            f"unknown {sorted(set(yaml_cats) - set(CATEGORIES))}"
        )

    table: dict[str, set[str]] = {}
    for card_id, card in cards.items():
        issuer = str(card.get("issuer") or "")
        extra = yaml_cards.get(card_id) or {}
        if not isinstance(extra, dict) or not set(extra) <= {"names", "card_only"}:
            raise AliasDataError(f"aliases.yaml: cards.{card_id}: expected names / card_only")
        names = [
            str(card["name"]),
            *([short_names[card_id]] if card_id in short_names else []),
            *_strings(extra.get("names"), f"cards.{card_id}.names"),
        ]
        forms = {f for n in names for f in card_forms(n, issuer)}
        for n in _strings(extra.get("card_only"), f"cards.{card_id}.card_only"):
            forms |= card_forms(n, issuer, bare=False)
        table[card_id] = forms
    for cat in CATEGORIES:
        synonyms = _strings(yaml_cats[cat], f"categories.{cat}")
        table[cat] = {f for s in (cat, *synonyms) for f in category_forms(s)}
    for name in _strings(data["reserved"], "reserved"):
        if name in table:
            raise AliasDataError(f"aliases.yaml: reserved form {name!r} is listed twice")
        table[name] = set()

    _check_collisions(table)
    return {canonical: sorted(forms) for canonical, forms in table.items()}


def _check_collisions(table: Mapping[str, Iterable[str]]) -> None:
    owner: dict[str, str] = {}
    clashes: list[str] = []
    for canonical, forms in table.items():
        for form in (canonical, *forms):
            key = normalize_text(form)
            other = owner.setdefault(key, canonical)
            if normalize_text(other) != normalize_text(canonical):
                clashes.append(f"{form!r} ({key!r}) is claimed by {other!r} and {canonical!r}")
    if clashes:
        raise AliasDataError("alias collisions:\n  " + "\n  ".join(clashes))


def build_alias_map(
    *,
    aliases_path: Path = ALIASES_PATH,
    catalog_path: Path = TARGET_CARDS,
    short_names: Mapping[str, str] | None = None,
) -> AliasMap:
    """The alias map for scoring: card names and category names → catalog ids."""
    return AliasMap(
        alias_table(aliases_path=aliases_path, catalog_path=catalog_path, short_names=short_names)
    )


@lru_cache(maxsize=1)
def catalog_alias_map() -> AliasMap:
    """:func:`build_alias_map` over the repository's catalog and ``aliases.yaml`` (cached)."""
    return build_alias_map()
