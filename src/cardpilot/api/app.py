"""The demo API. Local only: ``cardpilot api serve`` binds to 127.0.0.1.

* ``POST /ask``: ``{question, user_id, arm?, thread_id?}`` → ``text/event-stream`` of
  ``status`` / ``answer`` / ``evidence`` / ``trace`` / ``error`` events (each ``data:`` line is
  one JSON object; see :mod:`cardpilot.api.service`).
* ``GET /health``, ``GET /users`` (ids with a persona label), ``GET /arms``.

Bad input is rejected before streaming starts (422, or 400 for a disabled arm). Once the stream
has started, every failure (including a Claude usage limit) arrives as an ``error`` event.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any, Final

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sse_starlette.sse import EventSourceResponse

from cardpilot.api.service import ARM_IDS, DEFAULT_ARM, CopilotService
from cardpilot.retrieval.sql import USER_ID

MAX_QUESTION_CHARS: Final = 1000
THREAD_ID_PATTERN: Final = r"^[A-Za-z0-9_.:-]{1,64}$"


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    user_id: str
    arm: str = DEFAULT_ARM
    thread_id: str | None = Field(default=None, pattern=THREAD_ID_PATTERN)

    @field_validator("question")
    @classmethod
    def _question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question is empty")
        return value

    @field_validator("user_id")
    @classmethod
    def _user(cls, value: str) -> str:
        value = value.strip()
        if not USER_ID.fullmatch(value):
            raise ValueError("user_id must look like u0001")
        return value

    @field_validator("arm")
    @classmethod
    def _arm(cls, value: str) -> str:
        value = value.strip().upper()
        if value not in ARM_IDS:
            raise ValueError(f"arm must be one of {', '.join(ARM_IDS)}")
        return value


def create_app(service: CopilotService | None = None) -> FastAPI:
    """The FastAPI app; ``service`` is injectable for tests (default: the real arms)."""
    app = FastAPI(title="CardPilot copilot (local demo)", version="0.1")
    holder: dict[str, CopilotService] = {}

    def svc() -> CopilotService:
        if "service" not in holder:
            holder["service"] = service or CopilotService()
        return holder["service"]

    @app.get("/health")
    def health() -> dict[str, Any]:
        s = svc()
        return {"status": "ok", "loaded_arms": [a for a in ARM_IDS if s.is_loaded(a)]}

    @app.get("/arms")
    def arms() -> list[dict[str, Any]]:
        return svc().arms()

    @app.get("/users")
    def users() -> list[dict[str, Any]]:
        try:
            return svc().users()
        except Exception as exc:
            raise HTTPException(503, f"user list unavailable: {exc}") from exc

    @app.post("/ask")
    async def ask(request: AskRequest) -> EventSourceResponse:
        s = svc()
        reason = s.disabled_reason(request.arm)
        if reason is not None:
            raise HTTPException(400, reason)
        if not s.known_user(request.user_id):
            raise HTTPException(422, f"unknown user {request.user_id}")

        async def events() -> AsyncIterator[dict[str, str]]:
            async for event in s.ask(
                request.question,
                user_id=request.user_id,
                arm=request.arm,
                thread_id=request.thread_id,
            ):
                yield {
                    "event": event.type,
                    "data": json.dumps(event.data, ensure_ascii=False, default=str),
                }

        return EventSourceResponse(events(), ping=15)

    return app


__all__ = ["MAX_QUESTION_CHARS", "AskRequest", "create_app"]
