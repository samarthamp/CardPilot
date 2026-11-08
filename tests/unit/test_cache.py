from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from cardpilot.llm.cache import ResponseCache, cache_key
from cardpilot.llm.claude_cli import CLIRequest, CLIResponse, TokenUsage

BASE = CLIRequest(
    prompt="p", model="claude-sonnet-5-5", system="s", json_schema={"a": 1}, effort="low"
)


def test_key_is_deterministic() -> None:
    same = CLIRequest(
        prompt="p", model="claude-sonnet-5-5", system="s", json_schema={"a": 1}, effort="low"
    )
    assert cache_key(BASE, "1.0.0") == cache_key(same, "1.0.0")


def test_key_changes_with_every_output_relevant_field() -> None:
    variants = [
        replace(BASE, prompt="q"),
        replace(BASE, model="claude-haiku-5-5"),
        replace(BASE, system="t"),
        replace(BASE, json_schema={"a": 2}),
        replace(BASE, effort="high"),
    ]
    keys = {cache_key(v, "1.0.0") for v in variants} | {cache_key(BASE, "1.0.0")}
    assert len(keys) == len(variants) + 1
    assert cache_key(BASE, "1.0.1") != cache_key(BASE, "1.0.0")


def test_round_trip_and_bookkeeping(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "c.sqlite")
    response = CLIResponse(
        text="OK",
        structured={"x": 1},
        model="claude-sonnet-5-5",
        usage_by_model={"claude-sonnet-5-5": TokenUsage(1, 2, 3, 4)},
        notional_cost_usd=0.5,
        duration_ms=10,
    )
    cache.put("k", response, cli_version="1.0.0")

    assert cache.get("k") == response
    assert cache.get("missing") is None
    assert cache.recorded_cli_versions() == ["1.0.0"]
    assert len(cache) == 1
