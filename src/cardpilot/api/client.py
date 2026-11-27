"""The demo API's HTTP client (used by ``app/streamlit_app.py``): JSON GETs and the ``/ask``
event stream, parsed into ``(event, data)`` pairs. ``TRANSPORT`` lets tests substitute an
``httpx.MockTransport`` for the network."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from typing import Any

import httpx

DEFAULT_URL = "http://127.0.0.1:8000"
TRANSPORT: httpx.BaseTransport | None = None  # tests only


def _client(base_url: str, timeout: httpx.Timeout | float) -> httpx.Client:
    return httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout, transport=TRANSPORT)


def get_json(base_url: str, path: str, *, timeout: float = 10.0) -> Any:
    with _client(base_url, timeout) as client:
        response = client.get(path)
        response.raise_for_status()
        return response.json()


def parse_sse(lines: Iterable[str]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Server-sent events → ``(event, data)``; comments (pings) and empty events are skipped."""
    event = "message"
    data: list[str] = []
    for raw in lines:
        line = raw.rstrip("\r")
        if not line:
            if data:
                text = "\n".join(data)
                try:
                    payload = json.loads(text)
                except json.JSONDecodeError:
                    payload = {"message": text}
                yield event, payload if isinstance(payload, dict) else {"value": payload}
            event, data = "message", []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "event":
            event = value
        elif field == "data":
            data.append(value)
    if data:
        yield event, json.loads("\n".join(data))


def _detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:500]
    detail = body.get("detail") if isinstance(body, dict) else body
    if isinstance(detail, list):  # FastAPI validation errors
        return "; ".join(str(d.get("msg", d)) if isinstance(d, dict) else str(d) for d in detail)
    return str(detail)


def stream_ask(
    base_url: str,
    question: str,
    *,
    user_id: str,
    arm: str | None = None,
    thread_id: str | None = None,
    read_timeout: float = 1500.0,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """POST /ask and yield its events. HTTP and connection failures become one ``error`` event."""
    payload: dict[str, Any] = {"question": question, "user_id": user_id}
    if arm:
        payload["arm"] = arm
    if thread_id:
        payload["thread_id"] = thread_id
    timeout = httpx.Timeout(10.0, read=read_timeout)
    try:
        with (
            _client(base_url, timeout) as client,
            client.stream("POST", "/ask", json=payload) as response,
        ):
            if response.status_code != 200:
                response.read()
                yield (
                    "error",
                    {"kind": "http", "status": response.status_code, "message": _detail(response)},
                )
                return
            yield from parse_sse(response.iter_lines())
    except httpx.HTTPError as exc:
        yield "error", {"kind": "connection", "message": f"{type(exc).__name__}: {exc}"}


__all__ = ["DEFAULT_URL", "TRANSPORT", "get_json", "parse_sse", "stream_ask"]
