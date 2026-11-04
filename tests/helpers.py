"""Test doubles shared by the unit tests (importable because pytest puts tests/ on sys.path)."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from typing import Any

from cardpilot.config import LLMSettings
from cardpilot.llm.client import LLMClient


def cli_payload(
    model: str = "claude-sonnet-5-5", result: str = "OK", **extra: Any
) -> dict[str, Any]:
    """A successful ``claude -p --output-format json`` result."""
    payload: dict[str, Any] = {
        "type": "result",
        "is_error": False,
        "result": result,
        "duration_ms": 1200,
        "total_cost_usd": 0.0012,
        "modelUsage": {
            model: {
                "inputTokens": 12,
                "outputTokens": 3,
                "cacheReadInputTokens": 6000,
                "cacheCreationInputTokens": 0,
            }
        },
    }
    payload.update(extra)
    return payload


def rate_limited_payload() -> dict[str, Any]:
    """The older usage-limit format; its epoch reset time is long past, so clients back off."""
    return {
        "type": "result",
        "is_error": True,
        "result": "Claude AI usage limit reached|1762600000",
    }


def session_limit_payload(resets: str = "7:10pm (Europe/Bucharest)") -> dict[str, Any]:
    """The subscription-window message the CLI printed on 2026-11-08 (see runs/ledger)."""
    return {
        "type": "result",
        "is_error": True,
        "result": f"You've hit your session limit · resets {resets}",
    }


def overloaded_payload() -> dict[str, Any]:
    return {"type": "result", "is_error": True, "result": "API Error: 529 Overloaded"}


class FakeRunner:
    """Stands in for subprocess.run: records every call and replays queued (returncode, stdout)."""

    def __init__(self, outcomes: list[tuple[int, dict[str, Any] | str]] | None = None) -> None:
        self.outcomes = list(outcomes or [])
        self.calls: list[dict[str, Any]] = []

    def __call__(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append({"command": command, **kwargs})
        if self.outcomes:
            code, out = self.outcomes.pop(0)
        else:
            code, out = 0, cli_payload(model=command[command.index("--model") + 1])
        stdout = out if isinstance(out, str) else json.dumps(out)
        return subprocess.CompletedProcess(command, code, stdout=stdout, stderr="")


def make_client(
    settings: LLMSettings,
    runner: FakeRunner,
    sleeps: list[float] | None = None,
    now: datetime | None = None,
) -> LLMClient:
    waits = sleeps if sleeps is not None else []
    fixed = now or datetime(2026, 11, 8, 16, 0, tzinfo=UTC)
    return LLMClient(
        settings,
        runner=runner,
        sleep=waits.append,
        clock=lambda: fixed,
        binary="/fake/claude",
        cli_version="9.9.9",
    )
