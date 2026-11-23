"""LLM-extracted regulation links (role ``kg_extractor``), verified against the clause text.

Four tasks share one static system prompt (the regulation texts, both vocabularies and every
task's instructions) and one output schema, so every call after the first reads the ~40k-token
prefix from Claude's prompt cache. Only the batch-specific part is in the user prompt:

* ``correspondence``: each 2022 Master Direction clause -> its 2025 Directions counterpart(s)
  and a change type (same / reworded / changed / removed) with a one-line note. Becomes
  ``(old)-[:SUCCEEDED_BY {change, note}]->(new)``.
* ``topics``: clause -> 1-3 topics from ``TOPICS``. Becomes ``(Clause)-[:ABOUT]->(Topic)``.
* ``charges``: charge kind (``CHARGE_KINDS``) -> governing clauses. Becomes
  ``(Fee|Term)-[:GOVERNED_BY]->(Clause)`` once the product subgraph is loaded.
* ``amendments_2024``: which 2022 clauses the March 2024 amendment changed, with the provision's
  earlier text. Becomes an earlier clause version and an ``AMENDED_BY`` link. That text is RBI's
  and can run to ~950 characters, so what is saved is a locator into the fetched amendment
  (``existing_ref``, see :mod:`cardpilot.kg.locator`), resolved again at build time.

Every link carries a short quote, checked deterministically against the cited clause's text;
misses are flagged, not dropped, so the spot-check (``data/kg/review/links_sample.jsonl``) sees
them. The raw structured outputs go to ``data/kg/extractions.jsonl`` so ``--no-llm`` rebuilds the
graph without any call.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from cardpilot.ingest.chunk import Chunk
from cardpilot.kg import locator
from cardpilot.kg.locator import LocatorError, SourceTexts
from cardpilot.kg.regulation import ClauseRecord, RegulationGraph
from cardpilot.kg.schema import (
    CHARGE_KINDS,
    DIRECTIONS_2025,
    MASTER_DIRECTION_2022,
    MD_2022_AMENDMENT_2024,
    TOPICS,
    clause_key,
)
from cardpilot.llm.client import LLMClient

log = logging.getLogger(__name__)

ROLE = "kg_extractor"
PROMPT_VERSION = "kg-links-v1"
TASKS: tuple[str, ...] = ("correspondence", "topics", "charges", "amendments_2024")
DOC_SOURCES: dict[str, str] = {"A": MASTER_DIRECTION_2022, "B": DIRECTIONS_2025}

CORRESPONDENCE_BATCH = 24
TOPIC_BATCH = 75
MIN_OWN_CHARS = 40  # clauses with less own text (headings only) are not sent item by item
MIN_QUOTE_CHARS = 12  # squashed characters

CHANGES: tuple[str, ...] = ("same", "reworded", "changed", "removed")
SHORT_QUOTE_CHARS = 300  # longer source passages are saved as locators, never verbatim


# --- prompt -----------------------------------------------------------------------------------

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_HEADER_NUMBER = re.compile(r"^\d{1,3}\.\s*")


def squash(text: str) -> str:
    """Lowercase alphanumerics only: quotes match across line breaks, dashes and quote marks."""
    return _NON_ALNUM.sub("", text.lower().replace("₹", "rs"))


def quote_in(quote: str, *texts: str) -> bool:
    needle = squash(quote)
    return len(needle) >= MIN_QUOTE_CHARS and any(needle in squash(t) for t in texts)


def _render_clauses(clauses: Sequence[ClauseRecord]) -> str:
    lines = []
    for clause in clauses:
        text = clause.own_text.strip()
        if "(" not in clause.para:
            text = _HEADER_NUMBER.sub("", text, count=1)
        lines.append(f"[{clause.para}] {text}")
    return "\n".join(lines)


def _base_clauses(graph: RegulationGraph, source_id: str) -> list[ClauseRecord]:
    return [c for c in graph.clauses_of(source_id) if c.version_of is None]


def system_prompt(graph: RegulationGraph, amendment_2024_chunks: Sequence[Chunk]) -> str:
    """The static part of every kg_extractor call (identical across calls, so it is cached)."""
    topics = "\n".join(f"- {name}: {desc}" for name, desc in TOPICS.items())
    charges = "\n".join(f"- {name}: {desc}" for name, desc in CHARGE_KINDS.items())
    doc_a = _render_clauses(_base_clauses(graph, MASTER_DIRECTION_2022))
    doc_b = _render_clauses(_base_clauses(graph, DIRECTIONS_2025))
    doc_c = "\n".join(chunk.text for chunk in amendment_2024_chunks)
    return f"""You are a careful analyst of Reserve Bank of India (RBI) credit-card regulation. \
You link clauses of the documents below, for a knowledge graph that answers questions about \
Indian credit cards. Use only the documents; never outside knowledge.

DOCUMENTS
- Document A: Master Direction - Credit Card and Debit Card - Issuance and Conduct Directions, \
2022 (consolidated, as updated on 7 March 2024). In force from 1 July 2022.
- Document B: Reserve Bank of India (Commercial Banks - Credit Cards and Debit Cards: Issuance and \
Conduct) Directions, 2025. In force from 28 November 2025; supersedes Document A for commercial \
banks.
- Document C: the 7 March 2024 amendment to Document A. Its Annex is a table flattened to text: \
each entry is the paragraph number of Document A ("Para of MD"), then the "Existing Provision" \
(before 7 March 2024), then the "Amended Provision". Part II lists new provisions; part III repeals.
Every clause of Documents A and B starts with its clause id in square brackets, e.g. [23(5)] or \
[8(a)]. A clause's sub-items follow it with longer ids ([23] -> [23(1)], [23(2)] ...). Footnote \
markers (lone roman numerals or digits) are not part of the text.

OUTPUT
Always return all four arrays (correspondences, topics, charge_links, amendments_2024). Fill only \
the one the user's task asks for and leave the others empty. Refer to clauses by the bracketed id \
only (e.g. "23(5)"), always the most specific id whose text supports the link, and say which \
document ("A" or "B") where asked.

QUOTES: every link needs a quote copied verbatim from the cited clause's own text or its \
sub-items: one contiguous span of about 6-25 words, without the bracketed id. Do not paraphrase, \
fix typos, or join separate sentences.

TASK correspondence (input: a list of Document A clause ids). For each listed clause, find the \
Document B clause(s) that carry the same provision, and classify the change:
- same: same substance and essentially the same wording;
- reworded: same substance, different wording or structure (renumbering does not count);
- changed: the substance differs (new or dropped obligations, different numbers, timelines, \
scope or entities). The note must say what changed, concretely, in one line;
- removed: Document B has no counterpart (new_paras empty, quote_new empty).
note: one line (under 30 words) on the substantive change, or on the shared substance for \
same/reworded. quote_old comes from the Document A clause, quote_new from the first Document B \
clause in new_paras. Use 1-4 new_paras; prefer the most specific ids.

TASK topics (input: a list of clause ids with their document). Assign each listed clause the \
1-3 topics from the vocabulary below that its own text is mainly about (one entry per clause and \
topic). Headings and sub-items are judged by their own text; do not tag a clause with a topic \
only its neighbours discuss.

TASK charges (input: the charge-kind vocabulary). For each charge kind, list the clauses of \
Document B, and separately of Document A, that directly regulate how that charge may be levied, \
computed, disclosed or changed. role "primary" for the clause that sets the rule, "related" for \
supporting disclosure or general rules. Skip kinds that no clause regulates. At most 6 clauses per \
kind and document.

TASK amendments_2024 (input: none). From Document C, list every provision of Document A that the \
amendment changed (Annex part I) or inserted (part II). para: the Document A clause id that now \
contains the provision (the most specific id that exists in Document A; Document A's sub-sub-items \
such as 9(b)(v) belong to clause 9(b)). amended_ref: the paragraph reference as printed in \
Document C (e.g. "9(b)(v)"). kind: amended or inserted. existing_text: for "amended", the complete \
Existing Provision text copied verbatim from Document C (for "inserted", empty). note: one line \
on what the amendment changed.

TOPIC VOCABULARY
{topics}

CHARGE KINDS
{charges}

===== DOCUMENT A (2022 Master Direction, as updated on 7 March 2024) =====
{doc_a}

===== DOCUMENT B (2025 Directions) =====
{doc_b}

===== DOCUMENT C (7 March 2024 amendment to Document A) =====
{doc_c}
"""


def _obj(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def output_schema() -> dict[str, Any]:
    """One schema for every task, so the tool definition (part of the cached prefix) is shared."""
    text = {"type": "string"}
    doc = {"type": "string", "enum": ["A", "B"]}
    return _obj(
        {
            "correspondences": {
                "type": "array",
                "items": _obj(
                    {
                        "old_para": text,
                        "new_paras": {"type": "array", "items": text},
                        "change": {"type": "string", "enum": list(CHANGES)},
                        "note": text,
                        "quote_old": text,
                        "quote_new": text,
                    }
                ),
            },
            "topics": {
                "type": "array",
                "items": _obj(
                    {
                        "doc": doc,
                        "para": text,
                        "topic": {"type": "string", "enum": list(TOPICS)},
                        "quote": text,
                    }
                ),
            },
            "charge_links": {
                "type": "array",
                "items": _obj(
                    {
                        "charge_kind": {"type": "string", "enum": list(CHARGE_KINDS)},
                        "doc": doc,
                        "para": text,
                        "role": {"type": "string", "enum": ["primary", "related"]},
                        "quote": text,
                    }
                ),
            },
            "amendments_2024": {
                "type": "array",
                "items": _obj(
                    {
                        "para": text,
                        "amended_ref": text,
                        "kind": {"type": "string", "enum": ["amended", "inserted"]},
                        "existing_text": text,
                        "note": text,
                    }
                ),
            },
        }
    )


@dataclass(frozen=True)
class Batch:
    task: str
    batch_id: str
    items: tuple[str, ...]  # "A:8(a)" style ids; empty for whole-document tasks

    def user_prompt(self) -> str:
        if self.task == "correspondence":
            listed = "\n".join(item.split(":", 1)[1] for item in self.items)
            return (
                "TASK correspondence. Document A clauses to map to Document B "
                f"({len(self.items)}, one correspondences entry each):\n{listed}"
            )
        if self.task == "topics":
            listed = "\n".join(f"{i.split(':', 1)[0]} {i.split(':', 1)[1]}" for i in self.items)
            return (
                f"TASK topics. Clauses to tag ({len(self.items)}; document then clause id):\n"
                f"{listed}"
            )
        if self.task == "charges":
            return "TASK charges. Cover every charge kind in the vocabulary."
        if self.task == "amendments_2024":
            return "TASK amendments_2024. List every amended or inserted provision in Document C."
        raise ValueError(f"unknown task {self.task!r}")


def _substantive(clause: ClauseRecord) -> bool:
    own = clause.own_text
    if "(" not in clause.para:
        own = _HEADER_NUMBER.sub("", own, count=1)
        if clause.title:
            own = own.replace(clause.title, "", 1)
    return len(own.strip()) >= MIN_OWN_CHARS


def _chunks_of(items: Sequence[str], size: int) -> list[tuple[str, ...]]:
    return [tuple(items[i : i + size]) for i in range(0, len(items), size)]


def plan_batches(graph: RegulationGraph) -> list[Batch]:
    a = [c for c in _base_clauses(graph, MASTER_DIRECTION_2022) if _substantive(c)]
    b = [c for c in _base_clauses(graph, DIRECTIONS_2025) if _substantive(c)]
    has_children = {c.parent_key for c in graph.clauses.values() if c.parent_key}
    # Correspondence: leaves, plus parents whose own text says something by itself.
    old = [f"A:{c.para}" for c in a if c.key not in has_children or len(c.own_text) > 200]
    tagged = [f"A:{c.para}" for c in a] + [f"B:{c.para}" for c in b]
    batches = [
        Batch("correspondence", f"correspondence-{i:02d}", items)
        for i, items in enumerate(_chunks_of(old, CORRESPONDENCE_BATCH))
    ]
    batches += [
        Batch("topics", f"topics-{i:02d}", items)
        for i, items in enumerate(_chunks_of(tagged, TOPIC_BATCH))
    ]
    batches.append(Batch("charges", "charges-00", ()))
    batches.append(Batch("amendments_2024", "amendments_2024-00", ()))
    return batches


# --- running ----------------------------------------------------------------------------------


@dataclass
class RawExtraction:
    """One call's structured output plus everything needed to rebuild and audit it."""

    task: str
    batch_id: str
    items: list[str]
    prompt_version: str
    requested_model: str
    effort: str | None
    model: str
    cache_key: str
    cache_hit: bool
    usage: dict[str, int]
    notional_usd: float
    output: dict[str, Any]


def run_batch(client: LLMClient, system: str, batch: Batch) -> RawExtraction:
    request = client.request_for(
        ROLE, batch.user_prompt(), system=system, json_schema=output_schema()
    )
    result = client.complete(request, role=ROLE)
    response = result.response
    usage = response.usage
    return RawExtraction(
        task=batch.task,
        batch_id=batch.batch_id,
        items=list(batch.items),
        prompt_version=PROMPT_VERSION,
        requested_model=request.model,
        effort=request.effort,
        model=response.model,
        cache_key=result.key,
        cache_hit=result.cache_hit,
        usage={
            "input": usage.input,
            "output": usage.output,
            "cache_read": usage.cache_read,
            "cache_creation": usage.cache_creation,
        },
        notional_usd=0.0 if result.cache_hit else response.notional_cost_usd,
        output=dict(response.structured or {}),
    )


def run_extraction(
    client: LLMClient,
    system: str,
    batches: Sequence[Batch],
    *,
    workers: int = 2,
    on_done: Callable[[RawExtraction], object] | None = None,
) -> list[RawExtraction]:
    """Run every batch: the first alone (it writes the prompt cache), the rest in parallel."""
    if not batches:
        return []
    lock = threading.Lock()
    done: list[RawExtraction] = []

    def one(batch: Batch) -> RawExtraction:
        log.info("kg extraction: %s (%d items)", batch.batch_id, len(batch.items))
        raw = run_batch(client, system, batch)
        with lock:
            done.append(raw)
            if on_done is not None:
                on_done(raw)
        return raw

    one(batches[0])
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(one, batches[1:]))
    order = {b.batch_id: i for i, b in enumerate(batches)}
    return sorted(done, key=lambda r: order[r.batch_id])


def save_extractions(raws: Iterable[RawExtraction], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(asdict(r), ensure_ascii=False, sort_keys=True) for r in raws]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def load_extractions(path: Path, prompt_version: str = PROMPT_VERSION) -> list[RawExtraction]:
    """The latest raw extraction of each batch made with ``prompt_version``."""
    if not path.exists():
        return []
    latest: dict[str, RawExtraction] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            raw = RawExtraction(**json.loads(line))
            if raw.prompt_version == prompt_version:
                latest[raw.batch_id] = raw
    return list(latest.values())


def to_locators(
    raw: RawExtraction, source_texts: SourceTexts, *, strict: bool = False
) -> RawExtraction:
    """``raw`` with every amendment's ``existing_text`` replaced by a locator (``existing_ref``).

    A passage that cannot be located in the parsed amendment is kept only if it is a short quote
    (<= SHORT_QUOTE_CHARS); a longer one is dropped (the item is then flagged as not found when
    links are built). ``strict`` raises instead, for the one-off migration.
    """
    items = raw.output.get("amendments_2024")
    if not items:
        return raw
    converted = []
    for item in items:
        item = dict(item)
        text = str(item.get("existing_text", "")).strip()
        if text:
            try:
                item["existing_ref"] = locator.make(
                    text, MD_2022_AMENDMENT_2024, source_texts(MD_2022_AMENDMENT_2024)
                )
                del item["existing_text"]
            except LocatorError:
                if strict:
                    raise
                log.warning("amendment %s: existing_text not locatable", item.get("para"))
                if len(text) > SHORT_QUOTE_CHARS:
                    item["existing_text"] = ""
                    item["existing_text_dropped"] = "not found in the parsed amendment"
        converted.append(item)
    return RawExtraction(**{**asdict(raw), "output": {**raw.output, "amendments_2024": converted}})


def migrate_to_locators(directory: Path, source_texts: SourceTexts) -> dict[str, int]:
    """One-off: rewrite extractions.jsonl and links.jsonl in ``directory`` with locators.

    Every line is kept (in order); only ``existing_text`` values change, each verified to resolve
    back to the exact text. Idempotent. Returns how many passages were replaced per file.
    """
    counts = {"extractions.jsonl": 0, "links.jsonl": 0}
    path = directory / "extractions.jsonl"
    if path.exists():
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = RawExtraction(**json.loads(line))
            new = to_locators(raw, source_texts, strict=True)
            counts[path.name] += sum(
                1 for item in new.output.get("amendments_2024", []) if "existing_ref" in item
            ) - sum(1 for item in raw.output.get("amendments_2024", []) if "existing_ref" in item)
            out.append(json.dumps(asdict(new), ensure_ascii=False, sort_keys=True))
        path.write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")
    path = directory / "links.jsonl"
    if path.exists():
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            props = row.get("props", {})
            text = props.get("existing_text")
            if isinstance(text, str) and text:
                props["existing_ref"] = locator.make(
                    text, MD_2022_AMENDMENT_2024, source_texts(MD_2022_AMENDMENT_2024)
                )
                del props["existing_text"]
                counts[path.name] += 1
            elif row.get("task") == "amendments_2024" and "existing_text" in props:
                props["existing_ref"] = None  # "inserted": no earlier text
                del props["existing_text"]
            out.append(json.dumps(row, ensure_ascii=False, sort_keys=True))
        path.write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")
    return counts


# --- verification -> links --------------------------------------------------------------------


@dataclass
class Link:
    """One verified (or flagged) extracted relationship between graph nodes."""

    link_id: str
    task: str
    rel: str  # SUCCEEDED_BY | ABOUT | GOVERNED_BY | AMENDED_BY | REMOVED
    src: str  # clause key, or the charge kind for GOVERNED_BY
    dst: str | None  # clause key or topic name; None for a removed 2022 clause
    props: dict[str, Any]
    quote_ok: bool
    flags: list[str] = field(default_factory=list)
    model: str = ""
    prompt_version: str = PROMPT_VERSION
    batch_id: str = ""

    def edge_props(self) -> dict[str, Any]:
        return {
            **self.props,
            "link_id": self.link_id,
            "quote_ok": self.quote_ok,
            "flags": list(self.flags),
            "model": self.model,
            "prompt_version": self.prompt_version,
            "extracted": True,
        }


def _link_id(task: str, *parts: object) -> str:
    digest = hashlib.sha256(json.dumps([task, *parts]).encode("utf-8")).hexdigest()[:12]
    return f"{task}:{digest}"


def _norm_para(para: str) -> str:
    return re.sub(r"[\s\[\]]", "", str(para)).removeprefix("para").removeprefix("¶")


class _Resolver:
    def __init__(self, graph: RegulationGraph) -> None:
        self.graph = graph

    def key(self, doc: str, para: str) -> str | None:
        source = DOC_SOURCES.get(doc)
        if source is None:
            return None
        para = _norm_para(para)
        try:
            key = clause_key(source, para)
        except ValueError:
            return None
        return key if key in self.graph.clauses else None

    def text(self, key: str) -> str:
        return self.graph.clauses[key].text


def links_from_extractions(
    raws: Iterable[RawExtraction],
    graph: RegulationGraph,
    amendment_2024_chunks: Sequence[Chunk] = (),
    source_texts: SourceTexts | None = None,
) -> list[Link]:
    """Turn raw outputs into links, checking keys and quotes (deterministic, no LLM).

    Saved amendment items carry a locator (``existing_ref``) instead of the text; it is
    resolved against ``source_texts`` (default: the parsed sources in data/interim/parsed/),
    and a locator that does not resolve raises :class:`LocatorError`.
    """
    resolve = _Resolver(graph)
    links: list[Link] = []
    for raw in raws:
        meta = {"model": raw.model, "prompt_version": raw.prompt_version, "batch_id": raw.batch_id}
        out = raw.output
        if raw.task == "correspondence":
            for item in out.get("correspondences", []):
                links.extend(_correspondence(item, resolve, meta))
        elif raw.task == "topics":
            for item in out.get("topics", []):
                links.extend(_topic(item, resolve, meta))
        elif raw.task == "charges":
            for item in out.get("charge_links", []):
                links.extend(_charge(item, resolve, meta))
        elif raw.task == "amendments_2024":
            for item in out.get("amendments_2024", []):
                links.extend(_amendment(item, resolve, meta, amendment_2024_chunks, source_texts))
    unique: dict[str, Link] = {}
    for link in links:
        unique.setdefault(link.link_id, link)
    return list(unique.values())


def _correspondence(
    item: Mapping[str, Any], resolve: _Resolver, meta: Mapping[str, str]
) -> list[Link]:
    flags: list[str] = []
    old = resolve.key("A", item.get("old_para", ""))
    if old is None:
        return [
            _unresolved(
                "correspondence", item, f"unknown Document A clause {item.get('old_para')!r}", meta
            )
        ]
    change = str(item.get("change", ""))
    note = str(item.get("note", "")).strip()
    quote_old, quote_new = str(item.get("quote_old", "")), str(item.get("quote_new", ""))
    old_ok = quote_in(quote_old, resolve.text(old))
    if not old_ok:
        flags.append("quote_old not found in the 2022 clause")
    targets = []
    for para in item.get("new_paras", []) or []:
        key = resolve.key("B", para)
        if key is None:
            flags.append(f"unknown Document B clause {para!r}")
        elif key not in targets:
            targets.append(key)
    base = {"change": change, "note": note, "quote_old": quote_old, "quote_new": quote_new}
    if change == "removed" or not targets:
        if change != "removed":
            flags.append("no valid Document B clause for a non-removed change")
        return [
            Link(
                _link_id("correspondence", old, None),
                "correspondence",
                "REMOVED",
                old,
                None,
                base,
                old_ok,
                flags,
                **meta,
            )
        ]
    new_ok = quote_in(quote_new, *(resolve.text(k) for k in targets))
    if not new_ok:
        flags.append("quote_new not found in the 2025 clause(s)")
    return [
        Link(
            _link_id("correspondence", old, key),
            "correspondence",
            "SUCCEEDED_BY",
            old,
            key,
            base,
            old_ok and new_ok,
            list(flags),
            **meta,
        )
        for key in targets
    ]


def _topic(item: Mapping[str, Any], resolve: _Resolver, meta: Mapping[str, str]) -> list[Link]:
    key = resolve.key(str(item.get("doc", "")), str(item.get("para", "")))
    topic = str(item.get("topic", ""))
    if key is None or topic not in TOPICS:
        return [_unresolved("topics", item, "unknown clause or topic", meta)]
    quote = str(item.get("quote", ""))
    ok = quote_in(quote, resolve.text(key))
    flags = [] if ok else ["quote not found in the clause"]
    return [
        Link(
            _link_id("topics", key, topic),
            "topics",
            "ABOUT",
            key,
            topic,
            {"quote": quote},
            ok,
            flags,
            **meta,
        )
    ]


def _charge(item: Mapping[str, Any], resolve: _Resolver, meta: Mapping[str, str]) -> list[Link]:
    key = resolve.key(str(item.get("doc", "")), str(item.get("para", "")))
    kind = str(item.get("charge_kind", ""))
    if key is None or kind not in CHARGE_KINDS:
        return [_unresolved("charges", item, "unknown clause or charge kind", meta)]
    quote = str(item.get("quote", ""))
    ok = quote_in(quote, resolve.text(key))
    flags = [] if ok else ["quote not found in the clause"]
    props = {"charge_kind": kind, "role": str(item.get("role", "")), "quote": quote}
    return [
        Link(
            _link_id("charges", kind, key),
            "charges",
            "GOVERNED_BY",
            kind,
            key,
            props,
            ok,
            flags,
            **meta,
        )
    ]


def _amendment(
    item: Mapping[str, Any],
    resolve: _Resolver,
    meta: Mapping[str, str],
    chunks: Sequence[Chunk],
    source_texts: SourceTexts | None = None,
) -> list[Link]:
    key = resolve.key("A", str(item.get("para", "")))
    if key is None:
        return [
            _unresolved(
                "amendments_2024", item, f"unknown Document A clause {item.get('para')!r}", meta
            )
        ]
    kind = str(item.get("kind", ""))
    ref_locator = item.get("existing_ref")
    if isinstance(ref_locator, dict):
        texts = source_texts or SourceTexts()
        existing = locator.resolve(ref_locator, texts(str(ref_locator.get("source_id", ""))))
    else:
        existing = str(item.get("existing_text", "")).strip()
        ref_locator = None
    ref = _norm_para(str(item.get("amended_ref", "")))
    flags: list[str] = []
    chunk_ids: list[str] = []
    if kind == "amended":
        needle = squash(existing)
        chunk_ids = [c.chunk_id for c in chunks if needle and needle in squash(c.text)]
        if not chunk_ids and needle:
            whole = squash("\n".join(c.text for c in chunks))
            if needle in whole:  # the provision runs across a chunk boundary
                head, tail = needle[:80], needle[-80:]
                chunk_ids = [
                    c.chunk_id for c in chunks if head in squash(c.text) or tail in squash(c.text)
                ]
        ok = bool(chunk_ids) and len(needle) >= MIN_QUOTE_CHARS
        if not ok:
            flags.append("existing_text not found in the 2024 amendment")
    else:
        ok = True
    props = {
        "kind": kind,
        "amended_ref": ref,
        "existing_text": existing,  # in memory only: save_links writes existing_ref instead
        "existing_ref": ref_locator,
        "note": str(item.get("note", "")).strip(),
        "chunk_ids": chunk_ids,
        "partial": bool(ref) and ref != resolve.graph.clauses[key].para,
        "source_id": MD_2022_AMENDMENT_2024,
    }
    return [
        Link(
            _link_id("amendments_2024", key, ref, kind),
            "amendments_2024",
            "AMENDED_BY",
            key,
            None,
            props,
            ok,
            flags,
            **meta,
        )
    ]


def _unresolved(task: str, item: Mapping[str, Any], why: str, meta: Mapping[str, str]) -> Link:
    return Link(
        _link_id(task, "unresolved", dict(item)),
        task,
        "UNRESOLVED",
        "",
        None,
        {"raw": dict(item)},
        False,
        [why],
        **meta,
    )


# --- files ------------------------------------------------------------------------------------


def existing_text(link: Link, source_texts: SourceTexts | None = None) -> str:
    """An amendment link's pre-amendment text: in memory, or resolved from its locator (links
    read back from links.jsonl hold only the locator)."""
    text = link.props.get("existing_text")
    if text is not None:
        return str(text)
    ref = link.props.get("existing_ref")
    if not ref:
        return ""
    texts = source_texts or SourceTexts()
    return locator.resolve(ref, texts(str(ref.get("source_id", ""))))


def _storable(link: Link) -> dict[str, Any]:
    """A link as saved: a located passage keeps only its locator, never the source text."""
    row = asdict(link)
    props = row["props"]
    if props.get("existing_ref") or not props.get("existing_text"):
        if "existing_ref" in props:
            props.pop("existing_text", None)
    elif len(str(props["existing_text"])) > SHORT_QUOTE_CHARS:
        raise LocatorError(f"link {link.link_id}: long existing_text without a locator")
    return row


def save_links(links: Sequence[Link], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(_storable(link), ensure_ascii=False, sort_keys=True) for link in links]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def review_sample(
    links: Sequence[Link], graph: RegulationGraph, *, n: int = 30, seed: int = 20261122
) -> list[dict[str, Any]]:
    """A seeded random sample of links for the spot-check, with short clause excerpts."""
    usable = [link for link in links if link.rel not in ("UNRESOLVED",)]
    rng = random.Random(seed)
    picked = rng.sample(usable, min(n, len(usable)))

    def excerpt(key: str | None) -> str | None:
        if key is None or key not in graph.clauses:
            return None
        text = " ".join(graph.clauses[key].text.split())
        return text if len(text) <= 300 else text[:297] + "..."

    return [
        {
            "link_id": link.link_id,
            "task": link.task,
            "rel": link.rel,
            "src": link.src,
            "dst": link.dst,
            **{
                k: v
                for k, v in link.props.items()
                if k not in ("existing_text", "existing_ref", "chunk_ids")
            },
            "quote_ok": link.quote_ok,
            "flags": link.flags,
            "src_excerpt": excerpt(link.src),
            "dst_excerpt": excerpt(link.dst),
            "verdict": None,  # for the reviewer: correct | wrong | unsure
        }
        for link in picked
    ]


def save_review_sample(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    path.write_text(text + ("\n" if rows else ""), encoding="utf-8")


def flag_rate(links: Sequence[Link]) -> dict[str, float]:
    """Share of links whose quote check failed, per task and overall."""
    stats: dict[str, float] = {}
    for task in (*TASKS, "all"):
        subset = [lk for lk in links if task == "all" or lk.task == task]
        if subset:
            stats[task] = sum(not lk.quote_ok for lk in subset) / len(subset)
    return stats
