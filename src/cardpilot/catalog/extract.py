"""Extract card facts from source documents with Claude, then check every quote against the text.

Prompts put the issuer-wide documents first and the card-specific part last. Measured on
2026-11-21 (CLI 2.1.326): that ordering does *not* let consecutive cards of one issuer reuse the
cached issuer documents, because the CLI's only cache breakpoint inside the user prompt is at its
end. Only the system prompt and schema (~1.2k tokens) are read from cache. Moving the issuer
documents into a system-prompt file would fix it; for a one-time,
15-call extraction it isn't worth the change.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from collections import defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

from cardpilot.catalog.schema import CATEGORIES, FIELDS, ExtractedFact, ReviewItem, TargetCard
from cardpilot.ingest.manifest import Source
from cardpilot.ingest.parse import Page, ParsedDocument
from cardpilot.llm.client import LLMClient, QuotaPausedError

log = logging.getLogger(__name__)

ISSUER_KINDS = frozenset({"mitc", "fee_schedule", "kfs"})

SYSTEM_PROMPT = (
    "You extract facts about Indian credit cards from official issuer documents. Rules: "
    "(1) Use only what the documents say; never use outside knowledge. Omit any field the "
    "documents do not state. "
    "(2) Every fact needs a quote copied character-for-character from the cited page (under "
    "about 300 characters) and the page number shown in that page's tag. "
    "(3) Use only the allowed field names and spend categories. Put anything that does not fit "
    'the value format (eligibility, exclusions, validity dates) in "conditions". '
    "(4) Issuer-wide documents describe many cards. Take card-specific values only from rows or "
    "sections about the requested card, and issuer-wide values (late fees, interest, cash "
    "advance) from the general sections. "
    "(5) If documents conflict, prefer the most recent one and name the older value in "
    '"conditions". '
    "(6) Amounts are in Indian rupees and exclude GST unless the document says otherwise. "
    "(7) In [table] blocks, a value printed once for a group of rows or columns (a merged cell) "
    "is repeated on every row and column it covers, so a card's row shows what applies to it. "
    "A cell whose text names specific cards (e.g. 'For MoneyBack, Freedom ...') applies only to "
    "the cards it names."
)


def render_document(source: Source, document: ParsedDocument, *, with_tables: bool) -> str:
    parts = [f'<document id="{source.id}" kind="{source.kind}" title="{source.title}">']
    for page in document.pages:
        parts.append(f'<page n="{page.number}">\n{page.text}')
        if with_tables and page.tables:
            for table in page.tables:
                rows = [" | ".join(cell.replace("\n", " ") for cell in row) for row in table]
                parts.append("[table]\n" + "\n".join(rows))
        parts.append("</page>")
    parts.append("</document>")
    return "\n".join(parts)


def documents_for(card: TargetCard, sources: Iterable[Source]) -> tuple[list[Source], list[Source]]:
    """(issuer-wide documents, card-specific documents) for one card, in manifest order."""
    issuer_docs, card_docs = [], []
    for source in sources:
        if card.card_id in source.cards:
            card_docs.append(source)
        elif source.issuer == card.issuer and source.kind in ISSUER_KINDS and not source.cards:
            issuer_docs.append(source)
    return issuer_docs, card_docs


def output_schema() -> dict[str, Any]:
    """The structured-output schema, identical for every card.

    ``--json-schema`` is part of the cached prefix (system prompt + schema), so keeping it
    constant lets every card read that prefix from cache. Source ids are therefore not an enum;
    they are checked afterwards (``review_flags`` marks any id outside the card's documents as
    "unknown source").
    """
    fact = {
        "type": "object",
        "properties": {
            "field": {"type": "string", "enum": sorted(FIELDS)},
            "value_json": {"type": "string", "description": "the value, encoded as JSON"},
            "unit": {"type": "string"},
            "conditions": {"type": "string"},
            "quote": {"type": "string"},
            "source_id": {"type": "string", "description": "id of the cited <document>"},
            "page": {"type": "integer"},
        },
        "required": ["field", "value_json", "unit", "conditions", "quote", "source_id", "page"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"facts": {"type": "array", "items": fact}, "notes": {"type": "string"}},
        "required": ["facts", "notes"],
        "additionalProperties": False,
    }


def build_prompt(card: TargetCard, issuer_block: str, card_block: str) -> str:
    fields = "\n".join(f"- {name}: {spec}" for name, spec in FIELDS.items())
    return (
        f"<issuer_documents>\n{issuer_block}\n</issuer_documents>\n\n"
        f"<card_documents>\n{card_block}\n</card_documents>\n\n"
        f"Extract every stated fact about this card: {card.name} (issuer: {card.issuer}).\n\n"
        f"Allowed fields and value formats:\n{fields}\n\n"
        f"Allowed spend categories: {', '.join(CATEGORIES)}.\n\n"
        "Return the facts with value_json holding the JSON-encoded value. In notes, list "
        "fields you could not find and any conflicts between documents."
    )


@dataclass(frozen=True)
class CardExtraction:
    card: TargetCard
    facts: list[ExtractedFact]
    notes: str
    dropped: list[str]  # facts whose value_json did not parse


def extract_card(
    client: LLMClient,
    card: TargetCard,
    sources: list[Source],
    documents: dict[str, ParsedDocument],
) -> CardExtraction:
    issuer_docs, card_docs = documents_for(card, sources)
    if not card_docs:
        raise ValueError(f"{card.card_id}: no card-specific documents in the manifest")
    issuer_block = "\n\n".join(
        render_document(s, documents[s.id], with_tables=True) for s in issuer_docs
    )
    card_block = "\n\n".join(
        render_document(s, documents[s.id], with_tables=True) for s in card_docs
    )
    request = client.request_for(
        "extractor",
        build_prompt(card, issuer_block, card_block),
        system=SYSTEM_PROMPT,
        json_schema=output_schema(),
    )
    result = client.complete(request, role="extractor")
    payload = result.response.structured or {}
    facts, dropped = _facts_from(payload)
    return CardExtraction(card, facts, str(payload.get("notes", "")), dropped)


def _facts_from(payload: dict[str, Any]) -> tuple[list[ExtractedFact], list[str]]:
    """The structured output's facts, and those whose value_json did not parse."""
    facts, dropped = [], []
    for raw in payload.get("facts", []):
        try:
            value = json.loads(raw["value_json"])
        except (json.JSONDecodeError, TypeError):
            dropped.append(f"{raw.get('field')}: {raw.get('value_json')!r}"[:200])
            continue
        facts.append(
            ExtractedFact(value=value, **{k: v for k, v in raw.items() if k != "value_json"})
        )
    return facts, dropped


# --- targeted extraction after H1 (2026-11-29) ------------------------------------------------
#
# H1 found facts missing from the catalog, or supported only by documents outside the corpus.
# The documents were added to the manifest, and data/catalog/supplements.yaml says, per card,
# which fields to extract from which pages. Each request reuses the extractor's system prompt and
# schema, sees only the named pages, and is told the facts already in the catalog so it adds new
# ones instead of rewording verified ones (a reworded fact would get a new id and lose its H1
# decision).


class SupplementRequest(BaseModel):
    """One card's targeted extraction: ``fields`` only, from ``sources`` only. A source is
    ``<source_id>`` (every page) or ``<source_id>:<page>`` / ``<source_id>:<first>-<last>``."""

    model_config = ConfigDict(extra="forbid")

    card_id: str
    fields: list[str]
    sources: list[str]
    why: str

    @field_validator("fields")
    @classmethod
    def _known_fields(cls, fields: list[str]) -> list[str]:
        if fields == ["all"]:  # a document new to the card's corpus: everything it states
            return list(FIELDS)
        unknown = [f for f in fields if f not in FIELDS]
        if unknown or not fields:
            raise ValueError(f"unknown or missing fields: {unknown}")
        return fields


def parse_source_ref(ref: str) -> tuple[str, set[int] | None]:
    """``id`` -> (id, None); ``id:3`` -> (id, {3}); ``id:3-5`` -> (id, {3, 4, 5})."""
    source_id, _, pages = ref.partition(":")
    if not pages:
        return source_id, None
    first, _, last = pages.partition("-")
    start, end = int(first), int(last or first)
    if end < start:
        raise ValueError(f"bad page range in {ref!r}")
    return source_id, set(range(start, end + 1))


def load_supplement_plan(path: Path) -> list[SupplementRequest]:
    if not path.exists():
        return []
    plan = [SupplementRequest.model_validate(r) for r in yaml.safe_load(path.read_text()) or []]
    seen: set[str] = set()
    for request in plan:
        if request.card_id in seen:
            raise ValueError(f"{request.card_id}: one supplement request per card")
        seen.add(request.card_id)
    return plan


def render_pages(source: Source, document: ParsedDocument, pages: set[int] | None) -> str:
    """Like :func:`render_document`, keeping only ``pages`` (all when None); page numbers
    stay those of the document, so quotes and page numbers are checked as usual."""
    if pages is None:
        return render_document(source, document, with_tables=True)
    kept = [p for p in document.pages if p.number in pages]
    missing = pages - {p.number for p in kept}
    if missing:
        raise ValueError(f"{source.id}: no page(s) {sorted(missing)}")
    return render_document(source, document.model_copy(update={"pages": kept}), with_tables=True)


def build_supplement_prompt(
    card: TargetCard, block: str, fields: list[str], existing: list[ExtractedFact]
) -> str:
    specs = "\n".join(f"- {name}: {FIELDS[name]}" for name in fields)
    known = "\n".join(
        f"- {fact.field}: {json.dumps(fact.value, ensure_ascii=False)}" for fact in existing
    )
    return (
        f"<documents>\n{block}\n</documents>\n\n"
        f"Extract only the fields below about this card: {card.name} (issuer: {card.issuer}), "
        "from the documents above.\n\n"
        f"Fields and value formats:\n{specs}\n\n"
        f"Allowed spend categories: {', '.join(CATEGORIES)}.\n\n"
        "The catalog already has these facts for these fields. Do not return them again, "
        f"even reworded; return only facts it lacks:\n{known or '(none)'}\n\n"
        "For reward_point_value_inr: if a document gives the value only through an explicit "
        "equivalence (a benefit stated as a percentage together with the points per rupee it "
        "means, or a conversion such as 'points x Rs 0.25 per point'), give that value and say "
        "in conditions how it follows from the quote.\n\n"
        "Return the facts with value_json holding the JSON-encoded value. In notes, list "
        "requested fields you could not find."
    )


def extract_supplement(
    client: LLMClient,
    card: TargetCard,
    request: SupplementRequest,
    sources: dict[str, Source],
    documents: dict[str, ParsedDocument],
    existing: list[ExtractedFact],
) -> CardExtraction:
    """LIVE: one extractor call for ``request``; facts outside its fields are dropped."""
    blocks = []
    for ref in request.sources:
        source_id, pages = parse_source_ref(ref)
        blocks.append(render_pages(sources[source_id], documents[source_id], pages))
    llm_request = client.request_for(
        "extractor",
        build_supplement_prompt(card, "\n\n".join(blocks), request.fields, existing),
        system=SYSTEM_PROMPT,
        json_schema=output_schema(),
    )
    result = client.complete(llm_request, role="extractor")
    payload = result.response.structured or {}
    facts, dropped = _facts_from(payload)
    kept = [f for f in facts if f.field in request.fields]
    dropped += [f"{f.field}: not requested" for f in facts if f.field not in request.fields]
    return CardExtraction(card, kept, str(payload.get("notes", "")), dropped)


def extract_all(
    client: LLMClient,
    cards: list[TargetCard],
    sources: list[Source],
    documents: dict[str, ParsedDocument],
    *,
    on_done: Callable[[CardExtraction], object] | None = None,
) -> tuple[list[CardExtraction], dict[str, str]]:
    """Extract every card; return (extractions, failures by card id).

    Issuers run in parallel (up to ``max_concurrency``); cards of one issuer run in order.
    ``on_done`` is called as soon as each card finishes, so a run that stops part-way (quota
    pause, crash) keeps its finished cards. A card that fails does not stop its issuer's other
    cards, except a quota pause, which stops that issuer's remaining cards too.
    """
    by_issuer: dict[str, list[TargetCard]] = defaultdict(list)
    for card in cards:
        by_issuer[card.issuer].append(card)
    failures: dict[str, str] = {}
    lock = threading.Lock()

    def run_issuer(issuer_cards: list[TargetCard]) -> list[CardExtraction]:
        done: list[CardExtraction] = []
        for index, card in enumerate(issuer_cards):
            log.info("extracting %s", card.card_id)
            try:
                extraction = extract_card(client, card, sources, documents)
            except QuotaPausedError as exc:
                with lock:
                    for skipped in issuer_cards[index:]:
                        failures[skipped.card_id] = f"paused: {exc}"
                break
            except Exception as exc:  # one bad card must not lose the others
                log.exception("extraction failed for %s", card.card_id)
                with lock:
                    failures[card.card_id] = f"{type(exc).__name__}: {exc}"
                continue
            if on_done is not None:
                on_done(extraction)
            done.append(extraction)
        return done

    workers = min(len(by_issuer), client.settings.max_concurrency) or 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        batches = list(pool.map(run_issuer, by_issuer.values()))
    order = {card.card_id: i for i, card in enumerate(cards)}
    extractions = sorted(
        (e for batch in batches for e in batch), key=lambda e: order[e.card.card_id]
    )
    return extractions, failures


# --------------------------------------------------------------------------------------------
# Quote verification: the cheap, deterministic check that decides what H1 reviews first.
# --------------------------------------------------------------------------------------------

_NON_ALNUM = re.compile(r"[^0-9a-z]+")


_INDIAN_UNIT = re.compile(r"(\d+(?:\.\d+)?)\s*(lakhs?|lacs?|crores?|cr)\b", re.IGNORECASE)
# Values that come from a whole table (one row per slab): no single quoted row holds them all.
TABLE_FIELDS = frozenset({"late_payment_fee_slabs"})


def squash(text: str) -> str:
    """Lowercase alphanumerics only, so line breaks, bullets and currency symbols don't matter."""
    return _NON_ALNUM.sub("", text.lower().replace("₹", "rs"))


def expand_indian_units(text: str) -> str:
    """Write lakh and crore amounts as digits ("₹4 lakh" -> "₹400000") so numbers compare."""

    def to_digits(match: re.Match[str]) -> str:
        factor = 10_000_000 if match.group(2).lower().startswith("cr") else 100_000
        return str(round(float(match.group(1)) * factor))

    return _INDIAN_UNIT.sub(to_digits, text)


def page_haystack(page: Page) -> str:
    """A page's text and table cells, normalised for quote matching.

    Cells are joined with spaces, not JSON-encoded: JSON escapes a newline inside a cell as a
    literal backslash-n, which left a stray "n" after squashing and hid genuine table quotes.
    """
    cells = " ".join(cell for table in page.tables for row in table for cell in row)
    return squash(expand_indian_units(f"{page.text} {cells}"))


def _numbers(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, bool):
        return found
    if isinstance(value, int | float):
        number = float(value)
        found.add(str(int(number)) if number.is_integer() else f"{number:g}".rstrip("0"))
    elif isinstance(value, dict):
        for item in value.values():
            found |= _numbers(item)
    elif isinstance(value, list):
        for item in value:
            found |= _numbers(item)
    return found


_THOUSANDS_SEP = re.compile(r"(?<=\d),(?=\d)")


def _number_pattern(number: str) -> re.Pattern[str]:
    """A number as a whole token ("50000" not inside "150000"; "3.5" also matches "3.50")."""
    if "." in number:
        whole, frac = number.split(".", 1)
        return re.compile(rf"(?<![\d.]){re.escape(whole)}\.{re.escape(frac)}0*(?!\d)")
    return re.compile(rf"(?<![\d.]){re.escape(number)}(?:\.0+)?(?!\d)")


def locate_number(
    number: str, documents: dict[str, ParsedDocument], sources: set[str], *, limit: int = 2
) -> list[str]:
    """Where a number appears in a card's corpus documents, as "<source> p<page>" labels.

    Shown on "number not in quote" flags so the reviewer (task H1) can see whether a value the
    quote doesn't show comes from elsewhere in the card's own documents (e.g. a spend condition in
    the T&C PDF while the quote is from the product page) or from nowhere in the corpus.
    """
    pattern = _number_pattern(number)
    found: list[str] = []
    for source_id in sorted(sources):
        document = documents.get(source_id)
        if document is None:
            continue
        for page in document.pages:
            cells = " ".join(cell for table in page.tables for row in table for cell in row)
            text = _THOUSANDS_SEP.sub("", expand_indian_units(f"{page.text} {cells}"))
            if pattern.search(text):
                found.append(f"{source_id} p{page.number}")
                if len(found) >= limit:
                    return found
    return found


def _with_locations(
    missing: list[str], documents: dict[str, ParsedDocument], sources: set[str]
) -> str:
    parts = []
    for number in sorted(missing):
        if len(number.replace(".", "")) < 3 and "." not in number:
            parts.append(number)  # too short to locate meaningfully (e.g. "4", "12")
            continue
        where = locate_number(number, documents, sources)
        parts.append(
            f"{number} ({'; '.join(where)})"
            if where
            else f"{number} (not in this card's documents)"
        )
    return ", ".join(parts)


def review_flags(
    fact: ExtractedFact, documents: dict[str, ParsedDocument], allowed_sources: set[str]
) -> list[str]:
    flags = []
    quote = squash(expand_indian_units(fact.quote))
    if len(quote) < 8:
        return ["quote missing"]
    document = documents.get(fact.source_id)
    if fact.source_id not in allowed_sources or document is None:
        return ["unknown source"]
    pages = {page.number: page_haystack(page) for page in document.pages}
    cited = pages.get(fact.page, "")
    if quote in cited:
        pass
    elif any(quote in text for text in pages.values()):
        flags.append("quote is on another page")
    else:
        flags.append("quote not found in source")
    missing = [n for n in _numbers(fact.value) if squash(n) not in quote and n not in {"0", "1"}]
    if fact.field in TABLE_FIELDS:
        # Check slab numbers against the cited page; "above ₹50,000" legitimately becomes 50001.
        missing = [
            n
            for n in missing
            if squash(n) not in cited and not (n.isdigit() and squash(str(int(n) - 1)) in cited)
        ]
    if missing:
        flags.append(f"number not in quote: {_with_locations(missing, documents, allowed_sources)}")
    if fact.field in {"reward_rule", "reward_exclusion"}:
        category = fact.value.get("category") if isinstance(fact.value, dict) else fact.value
        if category not in CATEGORIES:
            flags.append(f"unknown category: {category}")
    return flags


def fact_id(card_id: str, fact: ExtractedFact) -> str:
    """A review-item id derived from the fact's content, not its position in the output.

    Re-extracting a card (another model, a prompt change) then keeps the ids, and so the H1
    decisions, of facts that came out identical, while any changed fact gets a new id and has to
    be reviewed again. Positional ids would silently attach old decisions to different facts.
    """
    material = json.dumps(
        [fact.field, fact.value, fact.unit, fact.conditions, fact.source_id, fact.page, fact.quote],
        sort_keys=True,
        ensure_ascii=False,
    )
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:10]
    return f"{card_id}:{fact.field}:{digest}"


def review_items(
    extraction: CardExtraction, sources: dict[str, Source], documents: dict[str, ParsedDocument]
) -> list[ReviewItem]:
    issuer_docs, card_docs = documents_for(extraction.card, sources.values())
    allowed = {s.id for s in (*issuer_docs, *card_docs)}
    items: dict[str, ReviewItem] = {}
    for fact in extraction.facts:
        source = sources.get(fact.source_id)
        url = source.url if source else ""
        if source is not None and source.format == "pdf":
            url = f"{url}#page={fact.page}"
        item_id = fact_id(extraction.card.card_id, fact)
        # An exact duplicate fact collapses into one review item.
        items[item_id] = ReviewItem(
            item_id=item_id,
            card_id=extraction.card.card_id,
            card_name=extraction.card.name,
            url=url,
            flags=review_flags(fact, documents, allowed),
            **fact.model_dump(),
        )
    return list(items.values())


def save_extraction(extraction: CardExtraction, directory: Path) -> Path:
    """Write one card's raw extraction (facts, notes, dropped values) as JSON."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{extraction.card.card_id}.json"
    payload = {
        "card_id": extraction.card.card_id,
        "facts": [f.model_dump() for f in extraction.facts],
        "notes": extraction.notes,
        "dropped": extraction.dropped,
    }
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    return path


def load_extraction(card: TargetCard, directory: Path) -> CardExtraction | None:
    path = directory / f"{card.card_id}.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    facts = [ExtractedFact.model_validate(f) for f in payload.get("facts", [])]
    return CardExtraction(card, facts, payload.get("notes", ""), payload.get("dropped", []))
