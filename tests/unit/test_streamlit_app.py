"""The chat app under Streamlit's headless AppTest, against a fake API (httpx mock)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from cardpilot.api import client as api_client

APP = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"

USERS = [
    {"user_id": "u0001", "label": "u0001 · salaried, Pune · HDFC Millennia"},
    {"user_id": "u0439", "label": "u0439 · student, Agra · HDFC Millennia"},
]
ARMS = [
    {"id": "A1", "description": "Vector only.", "default": False, "enabled": True},
    {"id": "A5", "description": "LLM router.", "default": True, "enabled": True},
    {
        "id": "A6",
        "description": "Learned router.",
        "default": False,
        "enabled": False,
        "disabled_reason": "not trained",
    },
]


def sse(events: list[tuple[str, dict[str, Any]]]) -> bytes:
    return "".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in events).encode()


ANSWER_EVENTS = [
    ("status", {"stage": "start", "message": "Asking A5", "thread_id": "x"}),
    ("status", {"stage": "route", "message": "Route: vector, sql"}),
    (
        "answer",
        {
            "answer": "Millennia earns the most.",
            "value": 120.5,
            "citations": ["chunk:doc-a:structural:0001", "sql:transactions:t1"],
            "abstained": False,
        },
    ),
    (
        "evidence",
        {
            "n": 1,
            "id": "chunk:doc-a:structural:0001",
            "kind": "chunk",
            "title": "HDFC Millennia MITC, page 3",
            "text": "Five percent on Swiggy.",
            "url": "https://bank.example/a.pdf#page=3",
            "found": True,
        },
    ),
    (
        "evidence",
        {
            "n": 2,
            "id": "sql:transactions:t1",
            "kind": "sql",
            "title": "transactions t1",
            "row": {"txn_id": "t1", "amount_inr": 500.0},
            "sql": "SELECT * FROM transactions",
            "found": True,
        },
    ),
    (
        "trace",
        {
            "arm": "A5",
            "route": ["vector", "sql"],
            "sub_questions": {"sql": "my orders"},
            "sql": [{"sql": "SELECT 1", "status": "ok"}],
            "cypher": [{"template_id": "card_rules", "params": {"card": "x"}, "status": "ok"}],
            "llm_calls": 3,
            "tokens": {"in": 10, "out": 5},
            "notional_usd": 0.01,
            "latency_ms": {"total": 1500.0},
            "steps": ["redact: nothing"],
        },
    ),
    ("status", {"stage": "done", "message": "Done"}),
]


class FakeAPI:
    def __init__(self, ask_events: list[tuple[str, dict[str, Any]]], status: int = 200) -> None:
        self.ask_events = ask_events
        self.status = status
        self.asked: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/users":
            return httpx.Response(200, json=USERS)
        if request.url.path == "/arms":
            return httpx.Response(200, json=ARMS)
        if request.url.path == "/ask":
            self.asked.append(json.loads(request.content))
            if self.status != 200:
                return httpx.Response(self.status, json={"detail": "A6 is disabled"})
            return httpx.Response(
                200, content=sse(self.ask_events), headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(404)


@pytest.fixture(autouse=True)
def _fresh_cache() -> None:
    st.cache_data.clear()  # the app caches /users and /arms per process


@pytest.fixture
def fake_api(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeAPI]:
    api = FakeAPI(ANSWER_EVENTS)
    monkeypatch.setattr(api_client, "TRANSPORT", httpx.MockTransport(api))
    return api


def run_app() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def test_sidebar_lists_users_and_enabled_arms(fake_api: FakeAPI) -> None:
    at = run_app()
    user_box, arm_box = at.sidebar.selectbox[0], at.sidebar.selectbox[1]
    assert user_box.options[0].startswith("u0001")
    assert user_box.value == "u0439"  # the demo user by default
    assert arm_box.value == "A5"
    assert len(arm_box.options) == 2  # A6 is disabled and not offered
    assert any("A6 unavailable" in c.value for c in at.sidebar.caption)


def test_question_renders_answer_evidence_and_trace(fake_api: FakeAPI) -> None:
    at = run_app()
    at.chat_input[0].set_value("Which card is best for food delivery?").run()
    assert not at.exception, at.exception

    asked = fake_api.asked[-1]
    assert asked["user_id"] == "u0439"
    assert asked["arm"] == "A5"
    assert asked["thread_id"]  # the conversation's id

    text = " ".join(m.value for m in at.markdown)
    assert "Millennia earns the most. [1] [2]" in text
    labels = [e.label for e in at.expander]
    assert "[1] HDFC Millennia MITC, page 3" in labels
    assert "[2] transactions t1" in labels
    assert "Trace" in labels
    assert any("page=3" in m.value for m in at.markdown)  # the "open the original" link
    assert any(c.value == "SELECT * FROM transactions" for c in at.code)
    assert [m.label for m in at.metric][:2] == ["LLM calls", "Tokens in/out"]

    # The turn stays in this conversation's history across reruns.
    at.run()
    assert "Millennia earns the most. [1] [2]" in " ".join(m.value for m in at.markdown)
    assert at.sidebar.selectbox[2].options == [f"Conversation 1 ({asked['thread_id']})"]


def test_new_conversation_starts_empty(fake_api: FakeAPI) -> None:
    at = run_app()
    at.chat_input[0].set_value("first").run()
    first_thread = fake_api.asked[-1]["thread_id"]
    at.sidebar.button[0].click().run()
    assert "Millennia" not in " ".join(m.value for m in at.markdown)
    at.chat_input[0].set_value("second").run()
    assert fake_api.asked[-1]["thread_id"] != first_thread


def test_error_events_are_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    events = [
        ("status", {"stage": "start", "message": "Asking A5"}),
        ("error", {"kind": "quota", "message": "Usage limit reached.", "resets_at": "19:10 IST"}),
    ]
    monkeypatch.setattr(api_client, "TRANSPORT", httpx.MockTransport(FakeAPI(events)))
    at = run_app()
    at.chat_input[0].set_value("q").run()
    assert not at.exception
    assert "resets at 19:10 IST" in at.error[0].value


def test_http_errors_are_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_client, "TRANSPORT", httpx.MockTransport(FakeAPI([], status=400)))
    at = run_app()
    at.chat_input[0].set_value("q").run()
    assert "A6 is disabled" in at.error[0].value


def test_unreachable_api_falls_back_to_a_text_box(monkeypatch: pytest.MonkeyPatch) -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(api_client, "TRANSPORT", httpx.MockTransport(down))
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.run()
    assert not at.exception
    assert "API unreachable" in at.sidebar.error[0].value
    assert at.sidebar.text_input[1].value == "u0439"


def test_parse_sse_skips_pings_and_joins_data_lines() -> None:
    lines = [": ping", "event: status", 'data: {"a":', "data: 1}", "", "data: [1]", ""]
    assert list(api_client.parse_sse(lines)) == [("status", {"a": 1}), ("message", {"value": [1]})]
