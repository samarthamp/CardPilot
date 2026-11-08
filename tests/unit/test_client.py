from __future__ import annotations

import json

import pytest

from cardpilot.config import LLMSettings
from cardpilot.llm.cache import ResponseCache, cache_key
from cardpilot.llm.claude_cli import CLIRequest
from cardpilot.llm.client import LLMClient, QuotaPausedError, ReplayMissError
from helpers import (
    FakeRunner,
    cli_payload,
    make_client,
    overloaded_payload,
    rate_limited_payload,
    session_limit_payload,
)

REQUEST = CLIRequest(prompt="hi", model="claude-sonnet-5-5")


def test_second_identical_request_is_served_from_cache(llm_settings: LLMSettings) -> None:
    runner = FakeRunner()
    client = make_client(llm_settings, runner)

    first = client.complete(REQUEST)
    second = client.complete(REQUEST)

    assert not first.cache_hit
    assert second.cache_hit
    assert second.response == first.response
    assert len(runner.calls) == 1
    lines = client.ledger.path.read_text().splitlines()
    assert [json.loads(line)["cache_hit"] for line in lines] == [False, True]


def test_use_cache_false_neither_reads_nor_writes(llm_settings: LLMSettings) -> None:
    runner = FakeRunner()
    client = make_client(llm_settings, runner)

    client.complete(REQUEST, use_cache=False)
    client.complete(REQUEST, use_cache=False)

    assert len(runner.calls) == 2
    assert len(client.cache) == 0


def test_rate_limit_backs_off_then_succeeds(llm_settings: LLMSettings) -> None:
    runner = FakeRunner(
        [(1, rate_limited_payload()), (1, rate_limited_payload()), (0, cli_payload())]
    )
    sleeps: list[float] = []
    client = make_client(llm_settings, runner, sleeps)

    result = client.complete(REQUEST)

    assert result.response.text == "OK"
    assert sleeps == [1, 2]


def test_persistent_rate_limit_pauses_cleanly(llm_settings: LLMSettings) -> None:
    runner = FakeRunner([(1, rate_limited_payload())] * 10)
    sleeps: list[float] = []
    client = make_client(llm_settings, runner, sleeps)

    with pytest.raises(QuotaPausedError):
        client.complete(REQUEST)

    assert sleeps == [1, 2, 4]  # the next wait (4s) would exceed the 10s budget
    assert json.loads(client.ledger.path.read_text().splitlines()[-1])["error"]


def test_request_for_uses_the_role_configuration(llm_settings: LLMSettings) -> None:
    client = make_client(llm_settings, FakeRunner())
    request = client.request_for("cheap", "question")
    assert (request.model, request.effort) == ("claude-haiku-5-5", None)


def test_replay_mode_serves_hits_and_refuses_misses(llm_settings: LLMSettings) -> None:
    live = make_client(llm_settings, FakeRunner())
    live.complete(REQUEST)  # records one entry with CLI version 9.9.9

    replay = LLMClient(llm_settings.model_copy(update={"mode": "replay"}))

    assert replay.cli_version == "9.9.9"
    assert replay.complete(REQUEST).cache_hit
    with pytest.raises(ReplayMissError):
        replay.complete(CLIRequest(prompt="never seen", model="claude-sonnet-5-5"))


def test_replay_mode_needs_a_single_recorded_cli_version(llm_settings: LLMSettings) -> None:
    cache = ResponseCache(llm_settings.cache_path)
    response = make_client(llm_settings, FakeRunner()).complete(REQUEST).response
    cache.put(cache_key(REQUEST, "0.0.1"), response, cli_version="0.0.1")

    with pytest.raises(ReplayMissError):
        LLMClient(llm_settings.model_copy(update={"mode": "replay"}))


def test_session_limit_sleeps_until_the_reset_then_succeeds(llm_settings: LLMSettings) -> None:
    # The clock reads 16:00 UTC; the limit resets at 7:10pm Bucharest = 17:10 UTC.
    runner = FakeRunner([(1, session_limit_payload()), (0, cli_payload())])
    sleeps: list[float] = []
    client = make_client(llm_settings, runner, sleeps)

    result = client.complete(REQUEST)

    assert result.response.text == "OK"
    margin = llm_settings.backoff.reset_margin_s
    assert sleeps == [70 * 60 + margin]


def test_reset_beyond_the_wait_cap_pauses_with_the_reset_time(llm_settings: LLMSettings) -> None:
    weekly = session_limit_payload("Nov 24, 9am (Asia/Kolkata)")
    runner = FakeRunner([(1, weekly)])
    sleeps: list[float] = []
    client = make_client(llm_settings, runner, sleeps)

    with pytest.raises(QuotaPausedError, match="resets at 2026-11-24"):
        client.complete(REQUEST)

    assert sleeps == []


def test_repeated_session_limits_stop_after_the_allowed_waits(llm_settings: LLMSettings) -> None:
    runner = FakeRunner([(1, session_limit_payload())] * 5)
    sleeps: list[float] = []
    client = make_client(llm_settings, runner, sleeps)

    with pytest.raises(QuotaPausedError):
        client.complete(REQUEST)

    assert len(sleeps) == llm_settings.backoff.max_reset_waits


def test_transient_overload_uses_exponential_backoff(llm_settings: LLMSettings) -> None:
    runner = FakeRunner([(1, overloaded_payload()), (0, cli_payload())])
    sleeps: list[float] = []
    client = make_client(llm_settings, runner, sleeps)

    client.complete(REQUEST)

    assert sleeps == [1]
