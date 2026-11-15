"""`cardpilot catalog ...`: extract card facts, check review progress, build cards.yaml."""

from __future__ import annotations

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from cardpilot.catalog.build import build_catalog, save_catalog
from cardpilot.catalog.extract import (
    CardExtraction,
    extract_all,
    extract_supplement,
    fact_id,
    load_extraction,
    load_supplement_plan,
    review_items,
    save_extraction,
)
from cardpilot.catalog.review import load_decisions, load_queue, progress, save_queue
from cardpilot.catalog.schema import ExtractedFact, ReviewDecision, ReviewItem, load_target_cards
from cardpilot.ingest.cli import load_parsed
from cardpilot.ingest.manifest import load_manifest
from cardpilot.llm.cli import client_for_run
from cardpilot.paths import CATALOG_DIR, INTERIM_DIR

app = typer.Typer(help="Card catalog: extract facts, review status, build.", no_args_is_help=True)
console = Console()
EXTRACTED_DIR = INTERIM_DIR / "catalog"
SUPPLEMENT_DIR = EXTRACTED_DIR / "supplement"  # targeted extractions after H1
SUPPLEMENT_PLAN = CATALOG_DIR / "supplements.yaml"


@app.command()
def extract(
    only: list[str] = typer.Option([], "--only", help="Extract only these card ids."),
) -> None:
    """LIVE: extract facts for the target cards, then rebuild the H1 review queue.

    Each card is saved to data/interim/catalog/ as soon as it finishes, and calls are cached, so
    re-running after a quota pause or failure only pays for the cards still missing.
    """
    sources = load_manifest()
    documents = {s.id: load_parsed(s.id) for s in sources}
    cards = [c for c in load_target_cards() if not only or c.card_id in only]
    client = client_for_run("catalog")
    extractions, failures = extract_all(
        client,
        cards,
        sources,
        documents,
        on_done=lambda extraction: save_extraction(extraction, EXTRACTED_DIR),
    )

    table = Table(title="Extraction")
    for column in ("card", "facts", "dropped", "notes"):
        table.add_column(column, overflow="fold")
    for extraction in extractions:
        table.add_row(
            extraction.card.card_id,
            str(len(extraction.facts)),
            str(len(extraction.dropped)),
            extraction.notes[:160],
        )
    console.print(table)
    queue = rebuild_queue()
    console.print(f"Review queue: {len(queue)} facts. Ledger: {client.ledger.path}")
    if failures:
        for card_id, reason in failures.items():
            console.print(f"[red]failed[/] {card_id}: {escape(reason[:300])}")
        raise typer.Exit(code=1)


def rebuild_queue() -> list[ReviewItem]:
    """Rewrite the H1 queue from every card extracted so far (flagged facts first)."""
    sources = load_manifest()
    by_id = {s.id: s for s in sources}
    documents = {s.id: load_parsed(s.id) for s in sources}
    items: list[ReviewItem] = []
    for card in load_target_cards():
        base = load_extraction(card, EXTRACTED_DIR)
        extra = load_extraction(card, SUPPLEMENT_DIR)
        parts = [e for e in (base, extra) if e is not None]
        if parts:
            merged = CardExtraction(
                card, [f for e in parts for f in e.facts], "", [d for e in parts for d in e.dropped]
            )
            items.extend(review_items(merged, by_id, documents))
    save_queue(items)
    return items


def verified_facts(
    card_id: str, base: CardExtraction | None, decisions: dict[str, ReviewDecision]
) -> list[ExtractedFact]:
    """A card's facts as H1 left them: rejected ones dropped, edits applied."""
    out: list[ExtractedFact] = []
    for fact in base.facts if base else []:
        decision = decisions.get(fact_id(card_id, fact))
        if decision is not None and decision.decision == "reject":
            continue
        if decision is not None and decision.decision == "edit":
            fact = fact.model_copy(
                update={
                    "value": decision.value,
                    "unit": decision.unit if decision.unit is not None else fact.unit,
                    "conditions": decision.conditions
                    if decision.conditions is not None
                    else fact.conditions,
                }
            )
        out.append(fact)
    return out


@app.command()
def supplement(
    only: list[str] = typer.Option([], "--only", help="Run only these card ids."),
) -> None:
    """LIVE: the targeted extractions in data/catalog/supplements.yaml (facts H1 found missing),
    then rebuild the H1 queue. Existing facts, and their decisions, are untouched."""
    plan = load_supplement_plan(SUPPLEMENT_PLAN)
    sources = load_manifest()
    by_id = {s.id: s for s in sources}
    documents = {s.id: load_parsed(s.id) for s in sources}
    cards = {c.card_id: c for c in load_target_cards()}
    decisions = load_decisions()
    client = client_for_run("catalog-supplement")
    table = Table("card", "facts", "dropped", "notes", title="Supplement")
    for request in plan:
        if only and request.card_id not in only:
            continue
        card = cards[request.card_id]
        base = load_extraction(card, EXTRACTED_DIR)
        existing = [
            f for f in verified_facts(card.card_id, base, decisions) if f.field in request.fields
        ]
        extraction = extract_supplement(client, card, request, by_id, documents, existing)
        save_extraction(extraction, SUPPLEMENT_DIR)
        table.add_row(
            card.card_id,
            str(len(extraction.facts)),
            str(len(extraction.dropped)),
            escape(extraction.notes[:160]),
        )
    console.print(table)
    queue_items = rebuild_queue()
    console.print(f"Review queue: {len(queue_items)} facts. Ledger: {client.ledger.path}")


@app.command()
def queue() -> None:
    """Rebuild the H1 review queue from the saved extractions (no LLM calls)."""
    items = rebuild_queue()
    flagged = sum(bool(item.flags) for item in items)
    cards = len({item.card_id for item in items})
    console.print(f"Review queue: {len(items)} facts from {cards} cards; {flagged} flagged.")


@app.command()
def status() -> None:
    """How far the H1 review has got."""
    counts = progress(load_queue(), load_decisions())
    console.print(counts)


@app.command()
def batches(
    size: int = typer.Option(10, help="Largest batch; each card is cut into near-equal batches."),
    force: bool = typer.Option(False, help="Replace existing batches even if some are claimed."),
) -> None:
    """Cut the undecided H1 facts into per-card batches that reviewers claim in the labeling app
    ("My batches" in its sidebar). Replacing batches archives the old claims."""
    import time

    from cardpilot.catalog import batches as B

    existing = B.load_batches()
    claimed = B.owners(B.load_claims())
    if existing and claimed and not force:
        console.print(
            f"[red]{len(claimed)} existing batch(es) are claimed; use --force to replace them "
            "(their claims are archived).[/red]"
        )
        raise typer.Exit(1)
    if B.CLAIMS.exists():  # new batch ids reuse old names: old claims must not carry over
        B.CLAIMS.rename(B.CLAIMS.with_name(f"claims.{int(time.time())}.jsonl"))
    made = B.make_batches(load_queue(), load_decisions(), target_size=size)
    B.save_batches(made)
    table = Table("batch", "facts")
    for batch in made:
        table.add_row(batch.batch_id, str(len(batch.item_ids)))
    console.print(table)
    total = sum(len(b.item_ids) for b in made)
    console.print(f"{len(made)} batches, {total} facts → {B.BATCHES}")


@app.command()
def build(
    draft: bool = typer.Option(False, help="Include unreviewed facts (a draft catalog)."),
) -> None:
    """Merge facts and review decisions into data/catalog/cards.yaml."""
    catalog, stats = build_catalog(
        load_target_cards(), load_queue(), load_decisions(), include_unreviewed=draft
    )
    save_catalog(catalog)
    console.print({k: round(v, 3) for k, v in stats.items()})
