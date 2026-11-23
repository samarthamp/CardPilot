"""Load the knowledge graph into Neo4j, one part at a time (``cardpilot kg build``).

Parts, each wiped and reloaded so a rebuild is idempotent:

* ``regulation``: Regulation and Clause nodes from document structure, HAS_CLAUSE, PART_OF,
  SUPERSEDES, AMENDS, the 2026 amendment's new ¶23(5) version with AMENDED_BY, INTRODUCES.
* ``links``: the LLM-extracted links (SUCCEEDED_BY, ABOUT -> Topic, the 2024 amendment's earlier
  clause versions). The 2024 versions change clause dates, so this part reloads ``regulation``
  first. ``--no-llm`` reuses ``data/kg/extractions.jsonl`` and makes no call. The 2024 versions'
  texts are saved as locators and resolved from the parsed amendment (data/interim/parsed/).
* ``product``: Issuer, Card, Network, Category, RewardRule, Fee, Term, Benefit, Merchant.

After any part, Fee/Term -[:GOVERNED_BY]-> Clause edges are recomputed from the charge links
whenever both sides are in the graph.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from neo4j import Driver

from cardpilot.catalog.build import CARDS_YAML, load_catalog
from cardpilot.config import KGSettings, get_settings, resolve_path
from cardpilot.ingest.chunk import Chunk
from cardpilot.ingest.manifest import load_manifest
from cardpilot.kg.extract import (
    Link,
    RawExtraction,
    existing_text,
    links_from_extractions,
    load_extractions,
    plan_batches,
    review_sample,
    run_extraction,
    save_extractions,
    save_links,
    save_review_sample,
    system_prompt,
    to_locators,
)
from cardpilot.kg.locator import SourceTexts
from cardpilot.kg.product import ProductGraph, build_product_graph, load_merchants
from cardpilot.kg.regulation import (
    ClauseRecord,
    RegulationGraph,
    VersionLink,
    build_regulation_graph,
    earlier_version,
    load_structural_chunks,
)
from cardpilot.kg.schema import (
    DIRECTIONS_2025,
    MASTER_DIRECTION_2022,
    MD_2022_AMENDMENT_2024,
    TOPICS,
)
from cardpilot.llm.client import LLMClient
from cardpilot.stores.neo4j import apply_schema, run_autocommit, run_write, write_rows

log = logging.getLogger(__name__)

PARTS: tuple[str, ...] = ("regulation", "links", "product")
REVIEW_SAMPLE = Path("review") / "links_sample.jsonl"


def kg_dir(settings: KGSettings | None = None) -> Path:
    return resolve_path((settings or get_settings().kg).extraction_dir)


def extractions_path(settings: KGSettings | None = None) -> Path:
    return kg_dir(settings) / "extractions.jsonl"


# --- inputs -------------------------------------------------------------------------------------


@dataclass
class RegulationInputs:
    graph: RegulationGraph
    chunks: dict[str, list[Chunk]]
    source_texts: SourceTexts = field(default_factory=SourceTexts)

    @property
    def amendment_2024_chunks(self) -> list[Chunk]:
        return self.chunks.get(MD_2022_AMENDMENT_2024, [])


def regulation_inputs() -> RegulationInputs:
    chunks = load_structural_chunks()
    return RegulationInputs(build_regulation_graph(load_manifest(), chunks), chunks)


# --- extracted links -> regulation graph ----------------------------------------------------------


def apply_amendments_2024(
    graph: RegulationGraph, links: Sequence[Link], source_texts: SourceTexts | None = None
) -> list[ClauseRecord]:
    """Earlier (pre-7 March 2024) versions of the 2022 clauses the amendment changed."""
    amendment = next((r for r in graph.regulations if r.id == MD_2022_AMENDMENT_2024), None)
    master = next((r for r in graph.regulations if r.id == MASTER_DIRECTION_2022), None)
    if amendment is None or master is None or not amendment.effective_from:
        return []
    amended_on = amendment.effective_from
    starts = master.effective_from or amended_on
    by_key: dict[str, list[Link]] = defaultdict(list)
    for link in links:
        if link.rel == "AMENDED_BY" and link.task == "amendments_2024" and link.quote_ok:
            by_key[link.src].append(link)
    created = []
    for key, group in sorted(by_key.items()):
        current = graph.clauses[key]
        current.amendment_note = "7 March 2024 amendment: " + "; ".join(
            lk.props["note"] for lk in group
        )
        texts = {lk.link_id: existing_text(lk, source_texts) for lk in group}
        amended = [lk for lk in group if lk.props["kind"] == "amended" and texts[lk.link_id]]
        whole_insert = any(
            lk.props["kind"] == "inserted" and not lk.props["partial"] for lk in group
        )
        if not amended:
            # A clause inserted as a whole starts on the amendment date. A sub-item inserted into
            # an older clause leaves its start date alone: there is no earlier text to version.
            if whole_insert:
                current.effective_from = amended_on
            continue
        current.effective_from = amended_on
        text = "\n...\n".join(texts[lk.link_id] for lk in amended)
        chunk_ids = list(dict.fromkeys(c for lk in amended for c in lk.props["chunk_ids"]))
        old = earlier_version(
            current,
            text,
            starts=starts,
            amended_on=amended_on,
            text_source_id=MD_2022_AMENDMENT_2024,
            chunk_ids=chunk_ids,
        )
        old.amendment_note = None
        if any(lk.props["partial"] for lk in amended):
            old.text_scope = "amended provisions only"
        graph.clauses[old.key] = old
        created.append(old)
        graph.versions.append(
            VersionLink(
                old.key,
                current.key,
                amended_on,
                MD_2022_AMENDMENT_2024,
                "; ".join(lk.props["note"] for lk in amended),
                change="amended",
            )
        )
    return created


def new_since_2022(graph: RegulationGraph, links: Sequence[Link]) -> dict[str, bool]:
    """2025 clauses with no 2022 predecessor (neither they nor a parent or sub-item has one)."""
    targets = {lk.dst for lk in links if lk.rel == "SUCCEEDED_BY" and lk.dst}
    result = {}
    for clause in graph.clauses_of(DIRECTIONS_2025):
        if clause.version_of is not None:
            continue
        para = clause.para
        family = {
            c.key
            for c in graph.clauses_of(DIRECTIONS_2025)
            if c.version_of is None
            and (c.para == para or c.para.startswith(para + "(") or para.startswith(c.para + "("))
        }
        result[clause.key] = not (family & targets)
    return result


# --- Cypher -----------------------------------------------------------------------------------

_REGULATION_LABELS = ("Regulation", "Clause", "Topic")
_PRODUCT_LABELS = (
    "Issuer",
    "Card",
    "Network",
    "Category",
    "RewardRule",
    "Fee",
    "Term",
    "Benefit",
    "Merchant",
)


def wipe(driver: Driver, labels: Sequence[str], settings: KGSettings | None = None) -> None:
    for label in labels:
        run_autocommit(
            driver,
            f"MATCH (n:{label}) CALL (n) {{ DETACH DELETE n }} IN TRANSACTIONS OF 1000 ROWS",
            settings=settings,
        )


def _clause_rows(graph: RegulationGraph, extracted: set[str]) -> list[dict[str, Any]]:
    return [{**c.row(), "extracted": c.key in extracted} for c in graph.clauses.values()]


def load_regulation(
    driver: Driver,
    graph: RegulationGraph,
    *,
    extracted_versions: Sequence[ClauseRecord] = (),
    settings: KGSettings | None = None,
) -> None:
    wipe(driver, _REGULATION_LABELS, settings)
    write_rows(
        driver,
        "UNWIND $rows AS row MERGE (r:Regulation {id: row.id}) SET r += row",
        [r.row() for r in graph.regulations],
        settings=settings,
    )
    extracted = {c.key for c in extracted_versions}
    write_rows(
        driver,
        "UNWIND $rows AS row MERGE (c:Clause {key: row.key}) SET c += row "
        "WITH c, row MATCH (r:Regulation {id: row.source_id}) MERGE (r)-[:HAS_CLAUSE]->(c)",
        _clause_rows(graph, extracted),
        settings=settings,
    )
    parents = [
        {"child": c.key, "parent": c.parent_key}
        for c in graph.clauses.values()
        if c.parent_key and c.parent_key in graph.clauses
    ]
    write_rows(
        driver,
        "UNWIND $rows AS row MATCH (c:Clause {key: row.child}), (p:Clause {key: row.parent}) "
        "MERGE (c)-[:PART_OF]->(p)",
        parents,
        settings=settings,
    )
    by_id = {r.id: r for r in graph.regulations}
    supersedes = [
        {
            "new": r.id,
            "old": old,
            "effective_from": r.effective_from,
            "scope": r.applies_to,
        }
        for r in graph.regulations
        for old in r.supersedes
        if old in by_id
    ]
    write_rows(
        driver,
        "UNWIND $rows AS row MATCH (n:Regulation {id: row.new}), (o:Regulation {id: row.old}) "
        "MERGE (n)-[s:SUPERSEDES]->(o) SET s.effective_from = row.effective_from, "
        "s.scope = row.scope",
        supersedes,
        settings=settings,
    )
    amends = [
        {"new": r.id, "old": old, "effective_from": r.effective_from}
        for r in graph.regulations
        for old in r.amends
        if old in by_id
    ]
    write_rows(
        driver,
        "UNWIND $rows AS row MATCH (n:Regulation {id: row.new}), (o:Regulation {id: row.old}) "
        "MERGE (n)-[a:AMENDS]->(o) SET a.effective_from = row.effective_from",
        amends,
        settings=settings,
    )
    versions = [
        {
            "old": v.old_key,
            "new": v.new_key,
            "props": {
                "effective_from": v.effective_from,
                "source_id": v.source_id,
                "note": v.note,
                "change": v.change,
                "extracted": v.new_key in extracted or v.old_key in extracted,
            },
        }
        for v in graph.versions
    ]
    write_rows(
        driver,
        "UNWIND $rows AS row MATCH (o:Clause {key: row.old}), (n:Clause {key: row.new}) "
        "MERGE (o)-[a:AMENDED_BY]->(n) SET a += row.props",
        versions,
        settings=settings,
    )
    introduced = [
        {"reg": v.source_id, "clause": v.new_key}
        for v in graph.versions
        if graph.clauses[v.new_key].text_source_id == v.source_id
    ]
    write_rows(
        driver,
        "UNWIND $rows AS row MATCH (r:Regulation {id: row.reg}), (c:Clause {key: row.clause}) "
        "MERGE (r)-[:INTRODUCES]->(c)",
        introduced,
        settings=settings,
    )


def load_links(
    driver: Driver,
    graph: RegulationGraph,
    links: Sequence[Link],
    *,
    settings: KGSettings | None = None,
) -> None:
    """Topics, ABOUT and SUCCEEDED_BY (the regulation part must be loaded with the versions)."""
    write_rows(
        driver,
        "UNWIND $rows AS row MERGE (t:Topic {name: row.name}) SET t.description = row.description",
        [{"name": n, "description": d} for n, d in TOPICS.items()],
        settings=settings,
    )
    about: list[dict[str, Any]] = [
        {"key": lk.src, "topic": lk.dst, "props": {**lk.edge_props(), "inherited": False}}
        for lk in links
        if lk.rel == "ABOUT"
    ]
    # Later and earlier versions of a clause are about what the clause is about.
    versions_of: dict[str, list[str]] = defaultdict(list)
    for clause in graph.clauses.values():
        if clause.version_of:
            versions_of[clause.version_of].append(clause.key)
    about += [
        {"key": version, "topic": row["topic"], "props": {**row["props"], "inherited": True}}
        for row in about[:]
        for version in versions_of.get(row["key"], [])
    ]
    write_rows(
        driver,
        "UNWIND $rows AS row MATCH (c:Clause {key: row.key}), (t:Topic {name: row.topic}) "
        "MERGE (c)-[a:ABOUT]->(t) SET a += row.props",
        about,
        settings=settings,
    )
    succeeded = [
        {"old": lk.src, "new": lk.dst, "props": lk.edge_props()}
        for lk in links
        if lk.rel == "SUCCEEDED_BY"
    ]
    write_rows(
        driver,
        "UNWIND $rows AS row MATCH (o:Clause {key: row.old}), (n:Clause {key: row.new}) "
        "MERGE (o)-[s:SUCCEEDED_BY]->(n) SET s += row.props",
        succeeded,
        settings=settings,
    )
    removed = [
        {
            "key": lk.src,
            "note": lk.props.get("note", ""),
            "quote_ok": lk.quote_ok,
            "link_id": lk.link_id,
        }
        for lk in links
        if lk.rel == "REMOVED"
    ]
    write_rows(
        driver,
        "UNWIND $rows AS row MATCH (c:Clause {key: row.key}) "
        "SET c.change_in_2025 = 'removed', c.change_note = row.note, "
        "c.change_link_id = row.link_id, c.change_quote_ok = row.quote_ok",
        removed,
        settings=settings,
    )
    if any(lk.rel == "SUCCEEDED_BY" for lk in links):
        flags = [{"key": k, "new": v} for k, v in new_since_2022(graph, links).items()]
        write_rows(
            driver,
            "UNWIND $rows AS row MATCH (c:Clause {key: row.key}) SET c.new_since_2022 = row.new",
            flags,
            settings=settings,
        )


def governed_by_rows(graph: RegulationGraph, links: Sequence[Link]) -> list[dict[str, Any]]:
    """charge kind -> clause rows, expanded to every version of each governing clause."""
    versions_of: dict[str, list[str]] = defaultdict(list)
    for clause in graph.clauses.values():
        if clause.version_of:
            versions_of[clause.version_of].append(clause.key)
    rows = []
    for lk in links:
        if lk.rel != "GOVERNED_BY" or lk.dst is None:
            continue
        rows.append(
            {"kind": lk.src, "key": lk.dst, "props": {**lk.edge_props(), "via_version": False}}
        )
        rows += [
            {"kind": lk.src, "key": v, "props": {**lk.edge_props(), "via_version": True}}
            for v in versions_of.get(lk.dst, [])
        ]
    return rows


def connect_charges(
    driver: Driver, rows: Sequence[Mapping[str, Any]], *, settings: KGSettings | None = None
) -> None:
    run_write(driver, "MATCH (:Fee|Term)-[g:GOVERNED_BY]->(:Clause) DELETE g", settings=settings)
    write_rows(
        driver,
        "UNWIND $rows AS row MATCH (c:Clause {key: row.key}) "
        "MATCH (f) WHERE (f:Fee OR f:Term) AND f.kind = row.kind "
        "MERGE (f)-[g:GOVERNED_BY]->(c) SET g += row.props",
        rows,
        settings=settings,
    )


def load_product(
    driver: Driver, product: ProductGraph, *, settings: KGSettings | None = None
) -> None:
    wipe(driver, _PRODUCT_LABELS, settings)

    def write(cypher: str, rows: Sequence[Mapping[str, Any]]) -> None:
        write_rows(driver, cypher, rows, settings=settings)

    write("UNWIND $rows AS row MERGE (c:Category {name: row.name})", product.categories)
    write(
        "UNWIND $rows AS row MERGE (i:Issuer {issuer_id: row.issuer_id}) "
        "SET i.name = row.name, i.entity_type = row.entity_type",
        product.issuers,
    )
    write(
        "UNWIND $rows AS row MERGE (c:Card {card_id: row.card_id}) SET c += row "
        "WITH c, row MATCH (i:Issuer {issuer_id: row.issuer_id}) MERGE (i)-[:ISSUES]->(c)",
        product.cards,
    )
    write("UNWIND $rows AS row MERGE (n:Network {name: row.name})", product.networks)
    write(
        "UNWIND $rows AS row "
        "MATCH (c:Card {card_id: row.card_id}), (n:Network {name: row.network}) "
        "CREATE (c)-[e:ON_NETWORK]->(n) SET e = row",
        product.on_network,
    )
    write(
        "UNWIND $rows AS row MATCH (c:Card {card_id: row.card_id}) "
        "MERGE (r:RewardRule {fact_id: row.fact_id}) SET r += row "
        "MERGE (c)-[:HAS_REWARD_RULE]->(r) "
        "WITH r, row MATCH (k:Category {name: row.category}) MERGE (r)-[:APPLIES_TO]->(k)",
        product.reward_rules,
    )
    write(
        "UNWIND $rows AS row "
        "MATCH (c:Card {card_id: row.card_id}), (k:Category {name: row.category}) "
        "CREATE (c)-[e:EXCLUDES]->(k) SET e = row",
        product.exclusions,
    )
    for label, rel, rows in (
        ("Fee", "HAS_FEE", product.fees),
        ("Term", "HAS_TERM", product.terms),
        ("Benefit", "OFFERS", product.benefits),
    ):
        write(
            f"UNWIND $rows AS row MATCH (c:Card {{card_id: row.card_id}}) "
            f"MERGE (n:{label} {{fact_id: row.fact_id}}) SET n += row MERGE (c)-[:{rel}]->(n)",
            rows,
        )
    write(
        "UNWIND $rows AS row MERGE (m:Merchant {merchant_id: row.merchant_id}) SET m += row "
        "WITH m, row MATCH (k:Category {name: row.category}) MERGE (m)-[:IN_CATEGORY]->(k)",
        product.merchants,
    )
    write(
        "UNWIND $rows AS row MATCH (r:RewardRule {fact_id: row.fact_id}), "
        "(m:Merchant {merchant_id: row.merchant_id}) MERGE (r)-[:FOR_MERCHANT]->(m)",
        product.rule_merchants,
    )


# --- orchestration ----------------------------------------------------------------------------


@dataclass
class BuildReport:
    parts: list[str]
    links: list[Link] = field(default_factory=list)
    raws: list[RawExtraction] = field(default_factory=list)
    product_skipped: list[str] = field(default_factory=list)
    llm_used: bool = False


def extract_links(
    inputs: RegulationInputs,
    *,
    client: LLMClient | None,
    settings: KGSettings | None = None,
) -> tuple[list[RawExtraction], list[Link]]:
    """Raw extractions (live through ``client``, or from disk when it is None) and links."""
    path = extractions_path(settings)
    if client is None:
        raws = load_extractions(path)
        if not raws:
            raise FileNotFoundError(f"no extractions in {path}; run without --no-llm first")
    else:
        system = system_prompt(inputs.graph, inputs.amendment_2024_chunks)
        batches = plan_batches(inputs.graph)
        done: list[RawExtraction] = []

        def keep(raw: RawExtraction) -> None:  # write as we go, so a paused run keeps its work
            done.append(to_locators(raw, inputs.source_texts))
            save_extractions(done, path)

        workers = min(2, client.settings.max_concurrency)
        raws = run_extraction(client, system, batches, workers=workers, on_done=keep)
        raws = [to_locators(raw, inputs.source_texts) for raw in raws]
        save_extractions(raws, path)
    links = links_from_extractions(
        raws, inputs.graph, inputs.amendment_2024_chunks, inputs.source_texts
    )
    directory = kg_dir(settings)
    save_links(links, directory / "links.jsonl")
    sample = directory / REVIEW_SAMPLE
    if not sample.exists():  # it collects the reviewer's verdicts: never overwrite it
        save_review_sample(review_sample(links, inputs.graph), sample)
    return raws, links


def build(
    driver: Driver,
    parts: Sequence[str],
    *,
    client: LLMClient | None = None,
    catalog_path: Path = CARDS_YAML,
    settings: KGSettings | None = None,
) -> BuildReport:
    """Rebuild ``parts``. ``client=None`` means no LLM: links come from data/kg/ only."""
    unknown = set(parts) - set(PARTS)
    if unknown:
        raise ValueError(f"unknown parts {sorted(unknown)}; choose from {PARTS}")
    report = BuildReport(list(parts), llm_used=client is not None)
    apply_schema(driver, settings)
    inputs = regulation_inputs()
    links: list[Link] = []
    if "links" in parts:
        report.raws, links = extract_links(inputs, client=client, settings=settings)
        versions = apply_amendments_2024(inputs.graph, links, inputs.source_texts)
        load_regulation(driver, inputs.graph, extracted_versions=versions, settings=settings)
        load_links(driver, inputs.graph, links, settings=settings)
    elif "regulation" in parts:
        load_regulation(driver, inputs.graph, settings=settings)
    if "product" in parts:
        product = build_product_graph(load_catalog(catalog_path), load_merchants())
        report.product_skipped = product.skipped
        load_product(driver, product, settings=settings)
    if "links" not in parts and "regulation" not in parts:
        # Product only: the regulation part stays as last built; reuse the saved charge links.
        saved = load_extractions(extractions_path(settings))
        links = links_from_extractions(
            saved, inputs.graph, inputs.amendment_2024_chunks, inputs.source_texts
        )
        apply_amendments_2024(inputs.graph, links, inputs.source_texts)
    # (The regulation part alone drops every extracted link, so links stays empty then.)
    connect_charges(driver, governed_by_rows(inputs.graph, links), settings=settings)
    report.links = links
    return report
