"""Labeling app for the human-in-the-loop tasks. Run with `make label`.

Tabs: H1 card-catalog review, H2 golden-set review, and H3 judge calibration (not run for v1).
Every decision is appended to a JSONL file in the repo the moment it is made, so a session can
stop at any point and resume later. Keyboard shortcuts: a accept, e edit, x reject,
? ambiguous, s skip, b back.

H1 can be split between reviewers using one running app (e.g. shared on the LAN): each picks a
name and a share of the cards in the sidebar (kept in the URL: ?reviewer=…&share=axis-sbi), and
every decision records who made it. Set LABEL_PASSWORD to require a password per session.
"""

from __future__ import annotations

import hmac
import html
import json
import os
import re
from collections import Counter
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

# Shared with the H2 tab: one keydown listener per page, scoped to the visible tab.
from golden_review import SHORTCUTS, golden_tab  # app/ is the script folder

from cardpilot.catalog.batches import (
    Batch,
    claim_next,
    load_batches,
    load_claims,
    owners,
    release,
    same_reviewer,
)
from cardpilot.catalog.batches import status as batch_status
from cardpilot.catalog.extract import documents_for
from cardpilot.catalog.review import load_decisions, load_queue, progress, record_decision
from cardpilot.catalog.schema import (
    FIELDS,
    ReviewDecision,
    ReviewItem,
    TargetCard,
    load_target_cards,
)
from cardpilot.ingest.cli import load_parsed
from cardpilot.ingest.manifest import Source, load_manifest
from cardpilot.ingest.parse import ParsedDocument

st.set_page_config(page_title="CardPilot labeling", layout="wide")

# H1 split between reviewers by bank (2026-11-28): each person reads only their own banks' shared
# fee schedules and MITCs, and the two halves of the remaining facts are about equal. "batches":
# small per-card batches (`cardpilot catalog batches`) that each reviewer claims as they go.
SHARES: dict[str, tuple[str, frozenset[str]]] = {
    "all": ("All cards", frozenset()),
    "batches": ("My batches (claim as you go)", frozenset()),
    "axis-sbi": ("Axis + SBI cards", frozenset({"axis", "sbi-card"})),
    "hdfc-icici": ("HDFC + ICICI cards", frozenset({"hdfc", "icici"})),
}

GUIDE = """
- **Judge each fact only against this card's documents in the corpus** (listed under "This card's
  documents"). If a fact is supported only by a page or PDF that isn't listed (e.g. a linked
  "click here" PDF), it doesn't count: **Edit** it to what the listed documents support, or
  **Reject** it, and say why in the Note. Don't use your own knowledge or the live website.
- **Accept [a]:** the quote or page supports the value exactly, including unit and conditions.
- **Edit [e]:** something is wrong but the right value is in the documents: fix the value (JSON),
  the unit and the Conditions (conditions such as caps, exclusions and minimums are part of
  the fact).
- **Reject [x]:** the documents don't support it, it belongs to another card, or it doesn't exist.
- **Ambiguous [?]:** the documents are unclear or contradict each other and you can't tell which
  is current.
- **Common traps:** points vs percent ("4 points per ₹150" is not 4%); caps and exclusions; the
  period of a fee-waiver threshold; every row of a late-fee slab table; fees before vs after
  GST; a shared table row that covers several card variants.
- **Red flags** say where else a number appears in this card's documents: open those pages.
"""


def password_ok() -> bool:
    """When LABEL_PASSWORD is set (the app shared on the LAN), ask for it once per session."""
    expected = os.environ.get("LABEL_PASSWORD", "")
    if not expected or st.session_state.get("authenticated"):
        return True
    entered = st.text_input("Password", type="password")
    if entered and hmac.compare_digest(entered.encode(), expected.encode()):
        st.session_state["authenticated"] = True
        st.rerun()
    if entered:
        st.error("Wrong password.")
    return False


def reviewer_and_share() -> tuple[str, str]:
    """The sidebar: who is labeling and which share of the cards they review. Both are kept in
    the URL, so a refresh or a bookmarked link keeps them."""
    params = st.query_params
    if "reviewer" not in st.session_state:
        st.session_state["reviewer"] = params.get("reviewer", "")
    if "share" not in st.session_state:
        wanted = params.get("share", "all")
        st.session_state["share"] = wanted if wanted in SHARES else "all"
    with st.sidebar:
        st.header("Reviewer")
        name = st.text_input(
            "Your name", key="reviewer", help="Recorded with every decision you make."
        ).strip()
        share = st.selectbox(
            "Your share",
            list(SHARES),
            key="share",
            format_func=lambda key: SHARES[key][0],
            help="When two people label at once, each picks a different share, so nobody "
            "reviews a fact the other is reviewing.",
        )
    if name:
        st.query_params["reviewer"] = name
    elif "reviewer" in st.query_params:
        del st.query_params["reviewer"]
    st.query_params["share"] = share
    return name, share


@st.cache_data(show_spinner=False)
def page_text(source_id: str, page: int) -> str:
    document: ParsedDocument = load_parsed(source_id)
    for candidate in document.pages:
        if candidate.number == page:
            tables = "\n\n".join(
                "\n".join(" | ".join(cell for cell in row) for row in table)
                for table in candidate.tables
            )
            return candidate.text + (f"\n\n[tables]\n{tables}" if tables else "")
    return ""


def highlighted(text: str, quote: str) -> str:
    """HTML-escaped page text with the quote marked, matching across whitespace differences."""
    escaped = html.escape(text)
    words = [re.escape(html.escape(word)) for word in quote.split()[:40]]
    if not words:
        return escaped
    pattern = re.compile(r"\s+".join(words), re.IGNORECASE)
    return pattern.sub(lambda m: f"<mark>{m.group(0)}</mark>", escaped, count=1)


def show_value(value: Any) -> None:
    if isinstance(value, dict | list):
        st.json(value)
    else:
        st.code(json.dumps(value, ensure_ascii=False))


# --- links to the corpus documents (every source a fact relies on can be opened and checked) ---


@st.cache_resource(show_spinner=False)
def manifest() -> dict[str, Source]:
    return {source.id: source for source in load_manifest()}


@st.cache_resource(show_spinner=False)
def target_cards() -> dict[str, TargetCard]:
    return {card.card_id: card for card in load_target_cards()}


def source_url(source_id: str, page: int | None = None) -> str | None:
    """The original document's URL, at the page for PDFs (#page=N); None if unknown."""
    source = manifest().get(source_id)
    if source is None:
        return None
    if page is not None and source.format == "pdf":
        return f"{source.url}#page={page}"
    return source.url


def card_documents(card_id: str) -> list[Source]:
    """The corpus for one card: its own documents first, then the issuer-wide ones."""
    card = target_cards().get(card_id)
    if card is None:
        return []
    issuer_docs, card_docs = documents_for(card, manifest().values())
    return [*card_docs, *issuer_docs]


_LOCATION = re.compile(r"\b([a-z0-9][a-z0-9-]*) p(\d+)\b")
_NUMBER_GROUP = re.compile(r"([0-9][0-9.]*) \(([^)]*)\)")


def flag_markdown(flag: str) -> tuple[str, list[tuple[str, str, int]]]:
    """A flag with every "<source> pN" location as a link, plus (number, source, page) triples."""
    locations: list[tuple[str, str, int]] = []
    if flag.startswith("number not in quote"):
        for group in _NUMBER_GROUP.finditer(flag):
            for loc in _LOCATION.finditer(group.group(2)):
                if loc.group(1) in manifest():
                    locations.append((group.group(1), loc.group(1), int(loc.group(2))))

    def link(match: re.Match[str]) -> str:
        url = source_url(match.group(1), int(match.group(2)))
        return f"[{match.group(0)}]({url})" if url else match.group(0)

    return _LOCATION.sub(link, flag), locations


def link_sources(text: str) -> str:
    """Turn mentions of corpus documents ("axis-ace-tnc page 1") into links; escape "$" so two
    dollar amounts in one text aren't rendered as LaTeX math."""
    ids = sorted(manifest(), key=len, reverse=True)
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(i) for i in ids) + r")\b(?:,?\s+(?:page|p\.?)\s*(\d+))?"
    )

    def link(match: re.Match[str]) -> str:
        page = int(match.group(2)) if match.group(2) else None
        url = source_url(match.group(1), page)
        return f"[{match.group(0)}]({url})" if url else match.group(0)

    return pattern.sub(link, text.replace("$", "\\$"))


def highlight_number(text: str, number: str) -> str:
    """HTML-escaped page text with a number marked, whatever its digit grouping (50000 / 50,000)."""
    escaped = html.escape(text)
    if "." in number:
        whole, frac = number.split(".", 1)
        body = ",?".join(whole) + r"\." + re.escape(frac) + "0*"
    else:
        body = ",?".join(number) + r"(?:\.0+)?"
    pattern = re.compile(rf"(?<![\d.,]){body}(?![\d])")
    return pattern.sub(lambda m: f"<mark>{m.group(0)}</mark>", escaped)


def page_box(markup: str) -> None:
    st.markdown(
        "<div style='white-space: pre-wrap; font-size: 0.85rem; max-height: 60vh; "
        f"overflow-y: auto'>{markup}</div>",
        unsafe_allow_html=True,
    )


def catalog_tab() -> None:
    items = load_queue()
    if not items:
        st.info("No review queue yet. Run `cardpilot catalog extract` first.")
        return
    reviewer, share = reviewer_and_share()
    label, issuers = SHARES[share]
    cards = target_cards()
    decisions = load_decisions()
    batches = load_batches()
    owner = owners(load_claims())
    # Facts in a batch someone else has claimed are theirs, whichever share you picked.
    theirs = {
        item_id
        for b in batches
        if b.batch_id in owner and not same_reviewer(owner[b.batch_id], reviewer)
        for item_id in b.item_ids
    }
    if share == "batches":
        ours = {
            item_id
            for b in batches
            if reviewer and b.batch_id in owner and same_reviewer(owner[b.batch_id], reviewer)
            for item_id in b.item_ids
        }
        mine = [i for i in items if i.item_id in ours]
        batch_sidebar(reviewer, batches, owner, decisions)
    else:
        mine = [
            i
            for i in items
            if i.item_id not in theirs
            and (not issuers or (i.card_id in cards and cards[i.card_id].issuer in issuers))
        ]
    with st.expander("How to decide (read this first)", expanded=not reviewer):
        st.markdown(GUIDE)
    counts = progress(items, decisions)
    st.progress(
        counts["decided"] / counts["total"],
        text=(
            f"{counts['decided']} / {counts['total']} decided · accepted {counts['accept']} · "
            f"edited {counts['edit']} · rejected {counts['reject']} · "
            f"ambiguous {counts['ambiguous']}"
        ),
    )
    if issuers or share == "batches":
        done = sum(1 for i in mine if i.item_id in decisions)
        scope = "Your batches" if share == "batches" else f"Your share ({label})"
        st.caption(f"{scope}: {done} / {len(mine)} decided")
    if not reviewer:
        st.warning("Enter your name in the sidebar to record decisions.")
    revisit = st.toggle("Revisit decided items", value=False)
    pool = mine if revisit else [i for i in mine if i.item_id not in decisions]
    if not pool:
        if share == "batches":
            next_batch_prompt(reviewer, batches, owner, decisions)
        elif issuers:
            st.success(f"All facts in your share ({label}) are reviewed. Thank you!")
        else:
            st.success("All facts reviewed. Run `cardpilot catalog build` to write cards.yaml.")
        return
    position = min(st.session_state.get("position", 0), len(pool) - 1)
    item: ReviewItem = pool[position]

    left, right = st.columns([3, 4], gap="large")
    with left:
        st.caption(f"Item {position + 1} of {len(pool)} · {item.item_id}")
        st.subheader(item.card_name)
        st.markdown(f"**{item.field}** — {FIELDS.get(item.field, '')}")
        show_value(item.value)
        if item.unit:
            st.markdown(f"**Unit:** {item.unit}")
        if item.conditions:
            st.markdown(f"**Conditions:** {link_sources(item.conditions)}")
        locations: list[tuple[str, str, int]] = []
        for flag in item.flags:
            markup, found = flag_markdown(flag)
            locations.extend(found)
            st.error(markup, icon="⚠️")
        previous = decisions.get(item.item_id)
        if previous is not None:
            by = f" by {previous.reviewer}" if previous.reviewer else ""
            st.info(f"Current decision: {previous.decision}{by}")

        locked = not reviewer  # decisions need a name
        buttons = st.columns(6)
        if buttons[0].button(
            "Accept [a]", type="primary", use_container_width=True, disabled=locked
        ):
            decide(item, "accept")
        if buttons[1].button("Edit [e]", use_container_width=True, disabled=locked):
            st.session_state["editing"] = item.item_id
        if buttons[2].button("Reject [x]", use_container_width=True, disabled=locked):
            decide(item, "reject")
        if buttons[3].button("Ambiguous [?]", use_container_width=True, disabled=locked):
            decide(item, "ambiguous")
        if buttons[4].button("Skip [s]", use_container_width=True):
            st.session_state["position"] = (position + 1) % len(pool)
            st.rerun()
        if buttons[5].button("Back [b]", use_container_width=True):
            st.session_state["position"] = max(0, position - 1)
            st.rerun()

        if st.session_state.get("editing") == item.item_id:
            with st.form("edit"):
                value_text = st.text_area(
                    "Corrected value (JSON)", json.dumps(item.value, ensure_ascii=False, indent=1)
                )
                unit = st.text_input("Unit", item.unit)
                conditions = st.text_area("Conditions", item.conditions)
                note = st.text_input("Note (optional)")
                if st.form_submit_button("Save edit", type="primary"):
                    try:
                        value = json.loads(value_text)
                    except json.JSONDecodeError as exc:
                        st.error(f"Value is not valid JSON: {exc}")
                    else:
                        decide(
                            item, "edit", value=value, unit=unit, conditions=conditions, note=note
                        )

    with right:
        st.markdown(f"**Quote** · [{item.source_id}, page {item.page}]({item.url})")
        st.markdown(f"> {item.quote}")
        with st.expander("Source page (quote highlighted)", expanded=True):
            page_box(highlighted(page_text(item.source_id, item.page), item.quote))
        # Every other place a flagged number appears in this card's documents, viewable here
        # (number highlighted) and linked to the original.
        for number, source_id, page in dict.fromkeys(locations):
            title = f"Where {number} appears: {source_id}, page {page}"
            with st.expander(title, expanded=False):
                url = source_url(source_id, page)
                if url:
                    st.markdown(f"[Open the original: {source_id}, page {page}]({url})")
                page_box(highlight_number(page_text(source_id, page), number))
        with st.expander("This card's documents (the corpus for this card)", expanded=False):
            for source in card_documents(item.card_id):
                url = source_url(source.id) or ""
                st.markdown(f"- [{source.title}]({url}) · `{source.id}` · {source.kind}")
    components.html(SHORTCUTS, height=0)


def claim_button(
    reviewer: str, batches: list[Batch], decisions: dict[str, ReviewDecision], *, key: str
) -> None:
    if st.button("Claim the next batch", key=key, type="primary", disabled=not reviewer):
        got = claim_next(reviewer, batches, decisions)
        st.session_state["claim_note"] = (
            "No open batches left."
            if got is None
            else f"You have batch {got.batch_id} ({len(got.item_ids)} facts)."
        )
        st.session_state["position"] = 0
        st.rerun()


def batch_sidebar(
    reviewer: str,
    batches: list[Batch],
    owner: dict[str, str],
    decisions: dict[str, ReviewDecision],
) -> None:
    """The batch board: totals, the claim button, your batches (with Release), all batches."""
    with st.sidebar:
        st.subheader("Batches")
        if not batches:
            st.info("No batches yet: run `cardpilot catalog batches`.")
            return
        note = st.session_state.pop("claim_note", None)
        if note:
            st.toast(note)
        states = {b.batch_id: batch_status(b, owner, decisions) for b in batches}
        tally = Counter(state for state, _ in states.values())
        st.caption(
            f"{len(batches)} batches: {tally['done']} done · {tally['claimed']} claimed · "
            f"{tally['open']} open"
        )
        claim_button(reviewer, batches, decisions, key="claim_sidebar")
        for b in batches:
            state, decided = states[b.batch_id]
            if state == "claimed" and same_reviewer(owner[b.batch_id], reviewer):
                left, right = st.columns([3, 2])
                left.markdown(f"**{b.batch_id}** · {decided}/{len(b.item_ids)}")
                if right.button(
                    "Release", key=f"release_{b.batch_id}", help="Give it back for someone else"
                ):
                    release(b.batch_id, reviewer)
                    st.rerun()
        with st.expander("All batches"):
            st.dataframe(
                [
                    {
                        "batch": b.batch_id,
                        "facts": len(b.item_ids),
                        "decided": states[b.batch_id][1],
                        "status": states[b.batch_id][0],
                        "reviewer": owner.get(b.batch_id, ""),
                    }
                    for b in batches
                ],
                hide_index=True,
            )


def next_batch_prompt(
    reviewer: str,
    batches: list[Batch],
    owner: dict[str, str],
    decisions: dict[str, ReviewDecision],
) -> None:
    """Shown in "My batches" mode when you have nothing left to decide."""
    if not batches:
        st.info("No batches yet: run `cardpilot catalog batches`.")
        return
    if not reviewer:
        st.info("Enter your name in the sidebar, then claim a batch.")
        return
    states = [batch_status(b, owner, decisions)[0] for b in batches]
    if "open" in states:
        st.info("Claim a batch to start, or the next one if you just finished one.")
        claim_button(reviewer, batches, decisions, key="claim_main")
    elif "claimed" in states:
        st.success("No open batches left; the others are finishing the rest. Thank you!")
    else:
        st.success("All batches are done. Run `cardpilot catalog build` to write cards.yaml.")


def decide(item: ReviewItem, decision: str, **edits: Any) -> None:
    reviewer = str(st.session_state.get("reviewer", ""))
    record_decision(item.item_id, decision, reviewer=reviewer, **edits)  # type: ignore[arg-type]
    st.session_state.pop("editing", None)
    st.rerun()


st.title("CardPilot labeling")
if not password_ok():
    st.stop()
h1, h2, h3 = st.tabs(["H1 · Card catalog", "H2 · Golden set", "H3 · Judge calibration"])
with h1:
    catalog_tab()
with h2:
    golden_tab()
with h3:
    st.info(
        "Not run for golden set v1: the judge was spot-checked against a human on 16 edge cases "
        "instead (see docs/results.md, Limitations)."
    )
