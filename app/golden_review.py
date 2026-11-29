"""H2 golden-set review tab.

``golden_tab()`` renders the tab inside the labeling app (``app/label.py``); run this file on its
own with ``uv run streamlit run app/golden_review.py``. Every decision is appended to
``evals/golden/v1/review/decisions.jsonl`` the moment it is made (``cardpilot.evaluation.golden.
review``), so a session can stop at any point and resume later. Keyboard shortcuts, as in H1:
a accept, e edit, x reject (then pick a reason code), s skip, b back.

Every widget key and session-state key starts with ``h2_`` so the tab can sit next to the H1
tab without clashing.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from cardpilot.agent.state import parse_evidence_id
from cardpilot.evaluation.golden import review
from cardpilot.evaluation.golden.corpus import Corpus
from cardpilot.evaluation.golden.review import PART_LABELS, PARTS, QueueItem
from cardpilot.evaluation.schema import VALUE_TYPES, GoldenItem
from cardpilot.ingest.chunk import Chunk
from cardpilot.ingest.manifest import Source, load_manifest

log = logging.getLogger(__name__)
ss = st.session_state

# The H1 listener, plus a visibility filter: Streamlit keeps every tab in the DOM, so only
# buttons on the visible tab may be clicked. The flag is shared with H1's script, so exactly one
# listener exists per page (a second one would click twice). label.py should import this.
SHORTCUTS = """
<script>
const doc = window.parent.document;
if (!doc.__cardpilotShortcuts) {
  doc.__cardpilotShortcuts = true;
  doc.addEventListener("keydown", (event) => {
    const tag = (event.target.tagName || "").toUpperCase();
    if (tag === "INPUT" || tag === "TEXTAREA" || event.ctrlKey || event.metaKey) return;
    const labels = {a: "Accept", e: "Edit", x: "Reject", "?": "Ambiguous", s: "Skip", b: "Back"};
    const label = labels[event.key];
    if (!label) return;
    // Only the selected tab's buttons: narrow to the panel of each selected tab (ARIA
    // aria-controls, nested tabs included), and skip hidden buttons. Either check alone keeps
    // a key on the H2 tab from clicking H1's (hidden) button of the same name.
    let scope = doc;
    for (const tab of doc.querySelectorAll('[role="tab"][aria-selected="true"]')) {
      const id = tab.getAttribute("aria-controls");
      const panel = id ? doc.getElementById(id) : null;
      if (panel && scope.contains(panel)) scope = panel;
    }
    const button = [...scope.querySelectorAll("button")]
      .find((b) => b.offsetParent !== null && b.innerText.trim().startsWith(label));
    if (button) { event.preventDefault(); button.click(); }
  });
}
</script>
"""

TYPE_NAMES = {
    "T1": "lookup",
    "T2": "relational",
    "T3": "aggregation",
    "T4": "temporal",
    "T5": "compositional",
    "T6": "unanswerable",
}
PART_HELP = {
    "t1": "Is the answer supported by the chunk shown, with one defensible answer?",
    "t4": "Are the dates and clause versions right for the date the question asks about?",
    "spot": "Does the paraphrase still mean what the template meant? Is the answer plausible?",
    "audit": "Was the critic right to reject this item? (Its reason appears after you decide.)",
}


# --- data (cached for the session; read-only) ----------------------------------------------


@st.cache_resource(show_spinner=False)
def corpus() -> Corpus | None:
    try:
        return Corpus.load()
    except (OSError, ValueError):
        log.exception("chunk files not available")
        return None


@st.cache_resource(show_spinner=False)
def manifest() -> dict[str, Source]:
    try:
        return {source.id: source for source in load_manifest()}
    except (OSError, ValueError):
        return {}


@st.cache_resource(show_spinner=False)
def clauses() -> dict[str, Any]:
    """The regulation graph's Clause records (built in memory from the chunks, as the T4 builder
    does; Neo4j is not touched). Empty if the inputs are missing."""
    try:
        from cardpilot.evaluation.golden.t4 import _Clauses

        return dict(_Clauses.load().clauses)
    except Exception:
        log.exception("clause records not available")
        return {}


# --- rendering helpers -----------------------------------------------------------------------


def md(text: str) -> str:
    """Escape "$" so two rupee/dollar amounts aren't rendered as LaTeX math."""
    return text.replace("$", "\\$")


def source_url(source_id: str, page: int | None = None) -> str | None:
    source = manifest().get(source_id)
    if source is None:
        return None
    if page is not None and source.format == "pdf":
        return f"{source.url}#page={page}"
    return source.url


def source_link(source_id: str, page: int | None = None) -> str:
    label = f"{source_id}, page {page}" if page is not None else source_id
    url = source_url(source_id, page)
    return f"[{label}]({url})" if url else label


def text_box(markup: str) -> None:
    st.markdown(
        "<div style='white-space: pre-wrap; font-size: 0.85rem; max-height: 50vh; "
        f"overflow-y: auto'>{markup}</div>",
        unsafe_allow_html=True,
    )


def chunk_or_none(chunk_id: str) -> Chunk | None:
    chunks = corpus()
    return chunks.by_id.get(chunk_id) if chunks is not None else None


def show_chunk(chunk_id: str, quotes: list[str], *, expanded: bool) -> None:
    chunk = chunk_or_none(chunk_id)
    if chunk is None:
        st.caption(f"`{chunk_id}`: chunk text not available (run `make data`).")
        return
    quote = next((q for q in quotes if q and review.quote_span(chunk.text, q)), None)
    found = " · quote highlighted" if quote else ""
    with st.expander(f"Chunk {chunk_id}{found}", expanded=expanded):
        st.markdown(f"Original: {source_link(chunk.source_id, chunk.page_start)}")
        text_box(review.mark_quote(chunk.text, quote))


def quotes_of(item: GoldenItem) -> dict[str, str]:
    meta = item.meta
    found: dict[str, str] = {}
    if isinstance(meta.get("support_quotes"), dict):
        found.update({k: v for k, v in meta["support_quotes"].items() if v})
    if meta.get("support_quote"):
        found.setdefault("new", meta["support_quote"])
    return found


def show_versions(item: GoldenItem) -> None:
    """T4: every clause version with its in-force period, quote highlighted."""
    quotes = quotes_of(item)
    records = clauses()
    for version in item.meta.get("versions", []):
        label = str(version.get("label", ""))
        quote = quotes.get("old" if label == "old" else "new", "")
        key = version.get("key")
        st.markdown(f"**{label.capitalize()} version** · in force {version.get('in_force', '?')}")
        record = records.get(key) if key else None
        if record is not None:
            where = record.text_source_id or record.source_id
            scope = f" · {record.text_scope}" if record.text_scope else ""
            st.caption(f"Clause `{key}`{scope} · {source_link(where, record.page)}")
            text_box(review.mark_quote(record.text, quote))
            if quote and review.quote_span(record.text, quote) is None:
                st.caption(f"The {label} quote is not in this clause's text.")
            continue
        if key:
            st.caption(f"Clause `{key}` (not in the clause data; its chunks follow)")
        chunk_ids = list(version.get("chunk_ids", []))
        holding = [
            c for c in chunk_ids if (ch := chunk_or_none(c)) and review.quote_span(ch.text, quote)
        ]
        for chunk_id in holding or chunk_ids[:1]:
            show_chunk(chunk_id, [quote], expanded=True)
        if not holding and quote:
            st.caption("The quote was not found in this version's chunks.")


def show_evidence(entry: QueueItem) -> None:
    item = entry.item
    meta = item.meta
    if meta.get("versions"):
        show_versions(item)
        st.divider()
    quotes = list(quotes_of(item).values())
    if quotes and not meta.get("versions"):
        st.markdown("**Support quote**")
        for quote in quotes:
            st.markdown("> " + md(" ".join(quote.split())))
    if item.gold.evidence_ids:
        st.caption("Gold evidence: " + " · ".join(f"`{e}`" for e in item.gold.evidence_ids))
    records = clauses()
    for n, eid in enumerate(item.gold.evidence_ids):
        parsed = parse_evidence_id(eid)
        if parsed.store == "vector":
            show_chunk(parsed.key, quotes, expanded=n == 0 and not meta.get("versions"))
        elif parsed.namespace == "Clause" and not meta.get("versions"):
            record = records.get(parsed.key)
            if record is None:
                continue
            quote = next((q for q in quotes if review.quote_span(record.text, q)), None)
            with st.expander(f"Clause {parsed.key}", expanded=False):
                st.markdown(source_link(record.text_source_id or record.source_id, record.page))
                text_box(review.mark_quote(record.text, quote))
    if item.gold.abstain:
        if meta.get("template_intent"):
            st.markdown(f"**Template intent:** {md(str(meta['template_intent']))}")
        st.caption(
            "Unanswerable item: no evidence. These are the corpus chunks lexically closest to the "
            "question; none should answer it."
        )
        for chunk_id in meta.get("nearest_chunk_ids", []):
            show_chunk(chunk_id, [], expanded=False)
    if meta.get("template_text"):
        st.markdown(f"**Template text (before paraphrase):** {md(str(meta['template_text']))}")
    if item.source_ids:
        st.markdown(
            "**Original documents:** " + " · ".join(source_link(s) for s in item.source_ids)
        )
    hidden = {"critic", "reject", "prompts", "roles"}
    with st.expander("All metadata", expanded=False):
        st.json({k: v for k, v in meta.items() if k not in hidden})


def critic_markdown(item: GoldenItem) -> str:
    reject = item.meta.get("reject") or {}
    critic = item.meta.get("critic") or {}
    if reject:
        return (
            f"The {reject.get('stage', 'critic')} rejected it as **{reject.get('reason_code')}**: "
            f"{md(str(reject.get('note', '')))}"
        )
    if critic:
        return (
            f"Critic verdict **{critic.get('verdict')}** ({critic.get('reason_code')}): "
            f"{md(str(critic.get('note', '')))}"
        )
    return "No critic note."


def decision_text(decision: review.GoldenDecision) -> str:
    text = decision.decision
    if decision.reason:
        text += f" ({decision.reason})"
    if decision.edits:
        text += " · " + json.dumps(decision.edits, ensure_ascii=False)
    if decision.note:
        text += f" · note: {decision.note}"
    return text


# --- decisions ---------------------------------------------------------------------------------


def decide(entry: QueueItem, decision: review.Verdict, **kwargs: Any) -> None:
    review.record_decision(entry, decision, **kwargs)
    ss.pop("h2_mode", None)
    if entry.part == "audit":
        ss["h2_reveal"] = entry.qid
    if ss.get("h2_revisit"):  # the item stays in the pool: move on to the next one
        key = f"h2_pos_{entry.part}"
        ss[key] = ss.get(key, 0) + 1
    st.rerun()


def edit_form(entry: QueueItem) -> None:
    item = entry.item
    suffix = f":{item.qid}"  # per-item keys, so a form never shows another item's text
    with st.form("h2_edit_form"):
        question = st.text_area("Question", item.question, key="h2_edit_question" + suffix)
        answer = st.text_area("Reference answer", item.gold.answer, key="h2_edit_answer" + suffix)
        value_type = st.selectbox(
            "Value type",
            VALUE_TYPES,
            index=VALUE_TYPES.index(item.gold.value_type),
            key="h2_edit_value_type" + suffix,
        )
        value_text = st.text_area(
            "Value (JSON: a number, true/false, a list of strings, an ISO date string, or null)",
            json.dumps(item.gold.value, ensure_ascii=False),
            key="h2_edit_value" + suffix,
        )
        note = st.text_input("Note (optional)", key="h2_edit_note" + suffix)
        if st.form_submit_button("Save edit", type="primary", key="h2_edit_submit"):
            try:
                value = json.loads(value_text)
            except json.JSONDecodeError as exc:
                st.error(f"Value is not valid JSON: {exc}")
                return
            proposed = {
                "question": question.strip(),
                "answer": answer.strip(),
                "value": value,
                "value_type": value_type,
            }
            original = {
                "question": item.question.strip(),
                "answer": item.gold.answer.strip(),
                "value": item.gold.value,
                "value_type": item.gold.value_type,
            }
            edits = {k: v for k, v in proposed.items() if v != original[k]}
            if not edits:
                st.error("Nothing changed. Use Accept if the item is right as drafted.")
                return
            try:
                review.apply_edit(item, edits)
            except ValueError as exc:
                st.error(f"The edited item is not valid: {exc}")
                return
            decide(entry, "edit", edits=edits, note=note)


def reject_form(entry: QueueItem) -> None:
    suffix = f":{entry.qid}"
    with st.form("h2_reject_form"):
        reason = st.selectbox(
            "Reason code",
            review.REASON_CODES,
            index=None,
            placeholder="Choose a reason code",
            format_func=lambda code: f"{code}: {review.REASON_MEANINGS[code]}",
            key="h2_reason" + suffix,
        )
        note = st.text_input("Note (optional)", key="h2_reject_note" + suffix)
        if st.form_submit_button("Confirm reject", type="primary", key="h2_reject_submit"):
            if reason is None:
                st.error("Pick a reason code first.")
                return
            decide(entry, "reject", reason=reason, note=note)


# --- the tab -----------------------------------------------------------------------------------


def progress_bars(counts: dict[review.Part, dict[str, int]]) -> None:
    columns = st.columns(len(PARTS))
    for column, part in zip(columns, PARTS, strict=True):
        row = counts[part]
        stale = f" · {row['stale']} changed" if row["stale"] else ""
        column.progress(
            row["decided"] / row["total"] if row["total"] else 1.0,
            text=(
                f"{PART_LABELS[part]}: {row['decided']} / {row['total']} · a {row['accept']} · "
                f"e {row['edit']} · x {row['reject']}{stale}"
            ),
        )


def golden_tab() -> None:
    drafts = review.Drafts.load()
    if not drafts.all_kept() and not drafts.all_rejected():
        st.info(
            "No golden-set drafts yet. Run `cardpilot golden draft --type T1` (and T4, T6) first."
        )
        return
    decisions = review.load_decisions()
    queue = review.build_queue(drafts, decisions)
    counts = review.progress(queue, decisions)
    progress_bars(counts)
    numbers = review.summary(queue, decisions)
    if numbers["done"]:
        st.success(
            "Every T1 and T4 item is decided and the spot-check is finished: ready to freeze."
        )
    with st.expander("Summary (numbers for the README)", expanded=False):
        st.markdown(review.summary_markdown(numbers))

    controls = st.columns([5, 2])
    if "h2_part" not in ss:  # start on the first unfinished part (once per session)
        ss["h2_part"] = next(
            (p for p in PARTS if counts[p]["decided"] < counts[p]["total"]), PARTS[0]
        )
    part: review.Part = controls[0].radio(
        "Part",
        PARTS,
        format_func=lambda p: PART_LABELS[p],
        horizontal=True,
        key="h2_part",
    )
    revisit = controls[1].toggle("Revisit decided items", value=False, key="h2_revisit")
    st.caption(PART_HELP[part])

    in_part = [e for e in queue if e.part == part]
    if part == "audit":
        revealed = next((e for e in in_part if e.qid == ss.get("h2_reveal")), None)
        if revealed is not None and (decision := review.current(revealed, decisions)):
            st.info(
                f"Last audit item ({revealed.qid}): you chose **{decision_text(decision)}**. "
                + critic_markdown(revealed.item)
            )
    if not in_part:
        st.info("Nothing in this part yet (its question types are not drafted).")
        return
    pool = in_part if revisit else [e for e in in_part if review.status(e, decisions) != "decided"]
    if not pool:
        st.success("This part is done. Toggle 'Revisit decided items' to look again.")
        components.html(SHORTCUTS, height=0)
        return
    pos_key = f"h2_pos_{part}"
    position = ss.get(pos_key, 0) % len(pool)
    entry = pool[position]
    item = entry.item
    decided = review.current(entry, decisions)

    left, right = st.columns([3, 4], gap="large")
    with left:
        st.caption(f"{PART_LABELS[part]} · item {position + 1} of {len(pool)} · {item.qid}")
        st.markdown(f"#### {md(item.question)}")
        template = f" · template `{item.template_id}`" if item.template_id else ""
        st.markdown(f"**{item.type}** {TYPE_NAMES.get(item.type, '')}{template}")
        st.markdown("**Reference answer**")
        st.markdown(md(item.gold.answer))
        st.markdown(f"**Value** ({item.gold.value_type})")
        st.code(json.dumps(item.gold.value, ensure_ascii=False))
        if item.gold.abstain:
            st.caption("Abstain item: the right behaviour is to say the documents don't cover it.")
        dates = [
            f"**{label}** {item.meta[k]}"
            for k, label in (("as_of_date", "Question date"), ("change_date", "Change date"))
            if item.meta.get(k)
        ]
        if dates:
            st.markdown(" · ".join(dates))
        for flag in item.meta.get("flags", []):
            st.warning(f"Builder flag: {flag}", icon="⚠️")
        leak = item.meta.get("leak")
        if isinstance(leak, dict) and leak.get("longest_shared_run"):
            st.caption(
                f"Longest run of content words shared with the evidence: "
                f"{leak['longest_shared_run']} ('{leak.get('ngram', '')}')"
            )
        previous = decisions.get(item.qid)
        if previous is not None and decided is None:
            st.warning(
                f"The draft changed since your decision ({decision_text(previous)}). "
                "Please decide again.",
                icon="🔁",
            )
        elif decided is not None:
            st.info(f"Current decision: {decision_text(decided)}")
        if part != "audit":
            with st.expander("Critic's note (open it after you've judged)", expanded=False):
                st.markdown(critic_markdown(item))
        elif decided is not None:
            st.markdown(critic_markdown(item))

        buttons = st.columns(5)
        if buttons[0].button("Accept [a]", type="primary", key="h2_accept", width="stretch"):
            decide(entry, "accept")
        if buttons[1].button("Edit [e]", key="h2_edit", width="stretch"):
            ss["h2_mode"] = ("edit", item.qid)
        if buttons[2].button("Reject [x]", key="h2_reject", width="stretch"):
            ss["h2_mode"] = ("reject", item.qid)
        if buttons[3].button("Skip [s]", key="h2_skip", width="stretch"):
            ss[pos_key] = (position + 1) % len(pool)
            ss.pop("h2_mode", None)
            st.rerun()
        if buttons[4].button("Back [b]", key="h2_back", width="stretch"):
            ss[pos_key] = max(0, position - 1)
            ss.pop("h2_mode", None)
            st.rerun()

        mode = ss.get("h2_mode")
        if mode == ("edit", item.qid):
            edit_form(entry)
        elif mode == ("reject", item.qid):
            reject_form(entry)

    with right:
        st.markdown("**Evidence**")
        show_evidence(entry)
    components.html(SHORTCUTS, height=0)


if __name__ == "__main__":
    st.set_page_config(page_title="CardPilot golden-set review", layout="wide")
    st.title("CardPilot labeling · H2 golden set")
    golden_tab()
