"""CardPilot chat demo: ask the copilot as one synthetic cardholder.

Run with ``make app`` (port 8502; the API must be up: ``make api``), or both with ``make demo``.
Local only. The app talks to the API over HTTP/SSE, so the models live in the API process.
"""

from __future__ import annotations

import json
import os
import uuid
from typing import Any

import streamlit as st

from cardpilot.api import client as api

st.set_page_config(page_title="CardPilot copilot", page_icon="💳", layout="wide")

ss = st.session_state
ss.setdefault("threads", {})  # thread id -> list of turns
ss.setdefault("thread", None)


def new_thread() -> str:
    thread = uuid.uuid4().hex[:12]
    ss.threads[thread] = []
    ss.thread = thread
    return thread


if ss.thread is None:
    new_thread()


@st.cache_data(ttl=300, show_spinner=False)
def fetch(base_url: str, path: str) -> Any:
    return api.get_json(base_url, path)


# --- sidebar -------------------------------------------------------------------------------

with st.sidebar:
    st.header("CardPilot copilot")
    st.caption("Local demo over synthetic cardholders. Not financial advice.")
    base_url = st.text_input("API URL", value=os.environ.get("CARDPILOT_API_URL", api.DEFAULT_URL))

    users: list[dict[str, Any]] = []
    arms: list[dict[str, Any]] = []
    try:
        users = fetch(base_url, "/users")
        arms = fetch(base_url, "/arms")
    except Exception as exc:
        st.error(f"API unreachable at {base_url}: {exc}. Start it with `make api`.")

    if users:
        labels = {u["user_id"]: u.get("label", u["user_id"]) for u in users}
        ids = list(labels)
        user_id = st.selectbox(
            "Cardholder",
            ids,
            index=ids.index("u0439") if "u0439" in ids else 0,
            format_func=lambda u: labels.get(u, u),
        )
    else:
        user_id = st.text_input("Cardholder id", value="u0439")

    enabled = [a for a in arms if a.get("enabled", True)] or [
        {"id": "A5", "description": "LLM router (product default)", "default": True}
    ]
    arm_ids = [a["id"] for a in enabled]
    default = next((i for i, a in enumerate(enabled) if a.get("default")), 0)
    descriptions = {a["id"]: a.get("description", "") for a in enabled}
    arm = st.selectbox(
        "Arm", arm_ids, index=default, format_func=lambda a: f"{a} · {descriptions.get(a, '')}"
    )
    st.caption(descriptions.get(arm, ""))
    disabled = [a for a in arms if not a.get("enabled", True)]
    for a in disabled:
        st.caption(f"{a['id']} unavailable: {a.get('disabled_reason') or 'disabled'}")

    st.divider()
    if st.button("New conversation", width="stretch"):
        new_thread()
    threads = list(ss.threads)
    ss.thread = st.selectbox(
        "Conversation",
        threads,
        index=threads.index(ss.thread),
        format_func=lambda t: f"Conversation {threads.index(t) + 1} ({t})",
    )
    st.caption("Each question is answered on its own: follow-ups do not yet see earlier turns.")


# --- rendering -----------------------------------------------------------------------------


def render_evidence(evidence: list[dict[str, Any]]) -> None:
    if not evidence:
        return
    st.markdown("**Evidence**")
    for item in evidence:
        mark = "" if item.get("found", True) else " (not found)"
        with st.expander(f"[{item.get('n', '?')}] {item.get('title', item['id'])}{mark}"):
            st.caption(item["id"])
            if item.get("url"):
                st.markdown(f"[Open the original]({item['url']})")
            if item.get("note"):
                st.caption(item["note"])
            if item.get("properties"):
                st.json(item["properties"], expanded=False)
            if item.get("row"):
                st.dataframe([item["row"]], hide_index=True)
            if item.get("sql"):
                st.code(item["sql"], language="sql")
            if item.get("text") and not item.get("row"):
                st.text(item["text"])


def render_trace(trace: dict[str, Any]) -> None:
    if not trace:
        return
    with st.expander("Trace"):
        tokens = trace.get("tokens", {})
        latency = trace.get("latency_ms", {})
        cols = st.columns(4)
        cols[0].metric("LLM calls", trace.get("llm_calls", 0))
        cols[1].metric("Tokens in/out", f"{tokens.get('in', 0)}/{tokens.get('out', 0)}")
        cols[2].metric("Notional $", f"{trace.get('notional_usd', 0.0):.4f}")
        cols[3].metric("Latency", f"{latency.get('total', 0.0) / 1000:.1f} s")
        st.markdown(f"**Arm** {trace.get('arm')} · **route** {trace.get('route') or 'fixed'}")
        if trace.get("sub_questions"):
            st.markdown("**Sub-questions**")
            st.json(trace["sub_questions"])
        if trace.get("rationale"):
            st.caption(f"Router: {trace['rationale']}")
        for q in trace.get("sql", []):
            st.markdown(f"**SQL** ({q.get('status')})")
            st.code(q["sql"], language="sql")
        for g in trace.get("cypher", []):
            if g.get("cypher"):
                st.markdown(f"**Cypher** ({g.get('status')})")
                st.code(g["cypher"], language="cypher")
            elif g.get("template_id"):
                params = json.dumps(g.get("params"), ensure_ascii=False)
                st.markdown(f"**Graph template** `{g['template_id']}` {params} ({g.get('status')})")
        st.markdown("**Steps**")
        st.code("\n".join(trace.get("steps", [])), language="text")


def render_answer(turn: dict[str, Any]) -> None:
    if turn.get("error"):
        err = turn["error"]
        text = err.get("message", "error")
        if err.get("resets_at"):
            text += f" (resets at {err['resets_at']})"
        st.error(text)
        return
    answer = turn.get("answer") or {}
    citations = answer.get("citations") or []
    markers = " ".join(f"[{i}]" for i in range(1, len(citations) + 1))
    body = answer.get("answer", "")
    if answer.get("abstained"):
        st.warning(body)
    else:
        st.markdown(f"{body} {markers}".strip())
    if answer.get("value") is not None:
        st.caption(f"Value: {json.dumps(answer['value'], ensure_ascii=False)}")
    st.caption(f"{turn.get('arm', '')} · {turn.get('user_id', '')}")
    render_evidence(turn.get("evidence", []))
    render_trace(turn.get("trace", {}))


# --- main ----------------------------------------------------------------------------------

st.title("Ask about your credit cards")
history: list[dict[str, Any]] = ss.threads[ss.thread]
for turn in history:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        render_answer(turn)

question = st.chat_input("e.g. Which of my cards earns the most on food delivery?")
if question:
    with st.chat_message("user"):
        st.markdown(question)
    turn: dict[str, Any] = {
        "question": question,
        "arm": arm,
        "user_id": user_id,
        "evidence": [],
        "trace": {},
    }
    with st.chat_message("assistant"):
        with st.status("Working…", expanded=True) as status:
            for event, data in api.stream_ask(
                base_url, question, user_id=user_id, arm=arm, thread_id=ss.thread
            ):
                if event == "status":
                    st.write(data.get("message", ""))
                elif event == "answer":
                    turn["answer"] = data
                elif event == "evidence":
                    turn["evidence"].append(data)
                elif event == "trace":
                    turn["trace"] = data
                elif event == "error":
                    turn["error"] = data
            if turn.get("error"):
                status.update(label="Failed", state="error", expanded=True)
            else:
                status.update(label="Answered", state="complete", expanded=False)
        render_answer(turn)
    history.append(turn)
