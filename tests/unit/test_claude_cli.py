from __future__ import annotations

import json
import stat
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from cardpilot.config import LLMSettings
from cardpilot.llm.cache import cache_key
from cardpilot.llm.claude_cli import (
    MAX_SYSTEM_PROMPT_BYTES,
    SCRUBBED_ENV_VARS,
    SYSTEM_PROMPT_FILE_THRESHOLD_BYTES,
    BinaryNotFoundError,
    ClaudeCLIError,
    CLIRequest,
    ModelMismatchError,
    QuotaExhaustedError,
    RateLimitedError,
    build_command,
    child_env,
    parse_reset_time,
    parse_result,
    resolve_binary,
    run,
)
from helpers import (
    FakeRunner,
    cli_payload,
    make_client,
    overloaded_payload,
    rate_limited_payload,
    session_limit_payload,
)

SONNET = "claude-sonnet-5-5"


def _parse(payload: dict[str, object] | str, *, model: str = SONNET, structured: bool = False):
    stdout = payload if isinstance(payload, str) else json.dumps(payload)
    return parse_result(0, stdout, "", requested_model=model, structured=structured)


def test_command_is_sealed_and_reads_the_prompt_from_stdin() -> None:
    request = CLIRequest(
        prompt="secret question",
        model=SONNET,
        system="sys",
        json_schema={"type": "object"},
        effort="low",
    )
    command = build_command("claude", request)

    assert command[:2] == ["claude", "-p"]
    assert command[-1] == "-"
    for flag in (
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--safe-mode",
    ):
        assert flag in command
    assert command[command.index("--tools") + 1] == ""
    assert command[command.index("--setting-sources") + 1] == ""
    assert command[command.index("--model") + 1] == SONNET
    assert command[command.index("--system-prompt") + 1] == "sys"
    assert command[command.index("--json-schema") + 1] == '{"type":"object"}'
    assert command[command.index("--effort") + 1] == "low"
    assert "secret question" not in command


def test_child_env_drops_session_variables_and_the_api_key() -> None:
    base = {
        "PATH": "/usr/bin",
        "ANTHROPIC_API_KEY": "sk-test",
        "CLAUDECODE": "1",
        "CLAUDE_PID": "7",
    }
    env = child_env(base)

    assert env["PATH"] == "/usr/bin"
    assert not SCRUBBED_ENV_VARS & env.keys()
    assert env["DISABLE_AUTOUPDATER"] == "1"
    assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"


def test_run_passes_prompt_on_stdin_from_an_empty_sandbox_dir() -> None:
    runner = FakeRunner()
    run(CLIRequest(prompt="hello", model=SONNET), binary="/x/claude", runner=runner)
    call = runner.calls[0]

    assert call["input"] == "hello"
    assert Path(call["cwd"]).name == "cardpilot-claude-sandbox"
    assert "ANTHROPIC_API_KEY" not in call["env"]


def test_parse_reads_text_usage_and_notional_cost() -> None:
    response = _parse(cli_payload(result="OK"))

    assert response.text == "OK"
    assert response.model == SONNET
    assert response.usage.cache_read == 6000
    assert response.usage.total == 12 + 3 + 6000
    assert response.notional_cost_usd == pytest.approx(0.0012)


def test_structured_output_prefers_the_dedicated_field() -> None:
    payload = cli_payload(result='{"a": 1}', structured_output={"a": 2}, num_turns=2)
    response = _parse(payload, structured=True)
    assert response.structured == {"a": 2}
    assert response.num_turns == 2


def test_structured_output_falls_back_to_fenced_json_in_the_result() -> None:
    payload = cli_payload(result='```json\n{"a": 1}\n```')
    assert _parse(payload, structured=True).structured == {"a": 1}


def test_missing_structured_output_is_an_error() -> None:
    with pytest.raises(ClaudeCLIError):
        _parse(cli_payload(result="not json"), structured=True)


def test_a_different_model_answering_is_rejected() -> None:
    with pytest.raises(ModelMismatchError):
        _parse(cli_payload(model="claude-haiku-4-5"), model="claude-haiku-5-5")


def test_a_dated_snapshot_of_the_requested_model_is_accepted() -> None:
    response = _parse(cli_payload(model="claude-haiku-5-5-20261001"), model="claude-haiku-5-5")
    assert response.model == "claude-haiku-5-5-20261001"


def test_a_model_sharing_only_a_prefix_is_rejected() -> None:
    with pytest.raises(ModelMismatchError):
        _parse(cli_payload(model="claude-sonnet-5-5"), model="claude-sonnet-5")


def test_usage_limit_errors_are_retryable() -> None:
    with pytest.raises(RateLimitedError):
        parse_result(
            1, json.dumps(rate_limited_payload()), "", requested_model=SONNET, structured=False
        )


def test_other_failures_are_not_retryable() -> None:
    with pytest.raises(ClaudeCLIError) as excinfo:
        parse_result(1, "", "segfault", requested_model=SONNET, structured=False)
    assert not isinstance(excinfo.value, RateLimitedError)


def test_resolve_binary_accepts_an_explicit_path(tmp_path: Path) -> None:
    binary = tmp_path / "claude"
    binary.write_text("#!/bin/sh\n")
    assert resolve_binary(str(binary)) == str(binary)
    with pytest.raises(BinaryNotFoundError):
        resolve_binary(str(tmp_path / "missing"))


# --- subscription usage windows --------------------------------------------------------------

# 18:00 in Bucharest (EET, UTC+2) on the day the catalog run hit its session limit.
NOV8_1600_UTC = datetime(2026, 11, 8, 16, 0, tzinfo=UTC)


def test_session_limit_is_a_quota_error_with_its_reset_time() -> None:
    with pytest.raises(QuotaExhaustedError) as excinfo:
        parse_result(
            1, json.dumps(session_limit_payload()), "", requested_model=SONNET, structured=False
        )
    assert isinstance(excinfo.value, RateLimitedError)  # still retryable
    assert excinfo.value.resets_at is not None


@pytest.mark.parametrize(
    ("message", "now", "expected"),
    [
        # later today, in the zone the message names
        (
            "You've hit your session limit · resets 7:10pm (Europe/Bucharest)",
            NOV8_1600_UTC,
            datetime(2026, 11, 8, 17, 10, tzinfo=UTC),
        ),
        # a clock time already past today means tomorrow
        (
            "You've hit your session limit · resets 7:10pm (Europe/Bucharest)",
            datetime(2026, 11, 8, 18, 0, tzinfo=UTC),
            datetime(2026, 11, 9, 17, 10, tzinfo=UTC),
        ),
        # a weekly limit with a date
        (
            "You've hit your weekly limit · resets Nov 24, 9am (Asia/Kolkata)",
            NOV8_1600_UTC,
            datetime(2026, 11, 24, 3, 30, tzinfo=UTC),
        ),
        # 12am / 12pm edge cases
        (
            "resets 12am (UTC)",
            NOV8_1600_UTC,
            datetime(2026, 11, 9, 0, 0, tzinfo=UTC),
        ),
        (
            "resets 12pm (UTC)",
            datetime(2026, 11, 8, 9, 0, tzinfo=UTC),
            datetime(2026, 11, 8, 12, 0, tzinfo=UTC),
        ),
        # the older epoch format
        (
            "Claude AI usage limit reached|1762600000",
            NOV8_1600_UTC,
            datetime(2025, 11, 8, 11, 6, 40, tzinfo=UTC),
        ),
        # no time at all
        ("You've hit your session limit", NOV8_1600_UTC, None),
    ],
)
def test_parse_reset_time(message: str, now: datetime, expected: datetime | None) -> None:
    assert parse_reset_time(message, now=now) == expected


def test_parse_reset_time_without_a_known_zone_uses_local_time() -> None:
    assert parse_reset_time("resets 7pm (Not/AZone)", now=NOV8_1600_UTC) is not None


def test_transient_overload_is_rate_limited_but_not_a_quota_window() -> None:
    with pytest.raises(RateLimitedError) as excinfo:
        parse_result(
            1, json.dumps(overloaded_payload()), "", requested_model=SONNET, structured=False
        )
    assert not isinstance(excinfo.value, QuotaExhaustedError)


# --- Large system prompts go through --system-prompt-file -------------------------------------


class _PromptFileRunner(FakeRunner):
    """Records what the CLI would see in --system-prompt-file while the call is running."""

    def __init__(self, raise_exc: BaseException | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.raise_exc = raise_exc
        self.file_path: Path | None = None
        self.file_bytes: bytes | None = None
        self.file_mode: int | None = None
        self.dir_mode: int | None = None

    def __call__(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "--system-prompt-file" in command:
            path = Path(command[command.index("--system-prompt-file") + 1])
            self.file_path = path
            self.file_bytes = path.read_bytes()
            self.file_mode = stat.S_IMODE(path.stat().st_mode)
            self.dir_mode = stat.S_IMODE(path.parent.stat().st_mode)
        if self.raise_exc is not None:
            self.calls.append({"command": command, **kwargs})
            raise self.raise_exc
        return super().__call__(command, **kwargs)


def _big_system(size_bytes: int) -> str:
    # Mixed ASCII and multi-byte text, so a chars-vs-bytes mix-up would show.
    unit = "Card fee ₹1,23,456 — cashback 5% «test» "
    text = unit * (size_bytes // len(unit.encode("utf-8")) + 1)
    return text + "END"


def test_small_system_prompt_keeps_the_argv_form_exactly() -> None:
    system = "x" * SYSTEM_PROMPT_FILE_THRESHOLD_BYTES  # exactly at the threshold
    runner = _PromptFileRunner()
    run(CLIRequest(prompt="q", model=SONNET, system=system), binary="/x/claude", runner=runner)
    command = runner.calls[0]["command"]

    assert command[command.index("--system-prompt") + 1] == system
    assert "--system-prompt-file" not in command
    assert runner.file_path is None


def test_threshold_is_measured_in_utf8_bytes_not_characters() -> None:
    # 11,000 rupee signs: 11k characters but 33k bytes, which is over the 32 KiB threshold.
    system = "₹" * 11_000
    assert len(system) < SYSTEM_PROMPT_FILE_THRESHOLD_BYTES < len(system.encode("utf-8"))
    runner = _PromptFileRunner()
    run(CLIRequest(prompt="q", model=SONNET, system=system), binary="/x/claude", runner=runner)

    assert "--system-prompt-file" in runner.calls[0]["command"]
    assert "--system-prompt" not in runner.calls[0]["command"]


def test_large_system_prompt_goes_through_a_private_file_that_is_then_removed() -> None:
    system = _big_system(150_000)
    runner = _PromptFileRunner()
    response = run(
        CLIRequest(prompt="q", model=SONNET, system=system), binary="/x/claude", runner=runner
    )
    call = runner.calls[0]
    command = call["command"]

    assert response.text == "OK"
    assert command[-1] == "-"
    assert "--system-prompt" not in command
    assert system not in command
    assert runner.file_bytes == system.encode("utf-8")
    assert runner.file_mode == 0o600
    assert runner.dir_mode == 0o700
    assert runner.file_path is not None
    assert runner.file_path.parent != Path(call["cwd"])  # not in the sandbox working directory
    assert not runner.file_path.exists()
    assert not runner.file_path.parent.exists()


def test_each_call_gets_its_own_prompt_file() -> None:
    system = _big_system(40_000)
    seen: list[Path] = []
    for _ in range(2):
        runner = _PromptFileRunner()
        run(CLIRequest(prompt="q", model=SONNET, system=system), binary="/x/claude", runner=runner)
        assert runner.file_path is not None
        seen.append(runner.file_path)
    assert seen[0] != seen[1]


def test_prompt_file_is_removed_after_a_cli_error() -> None:
    runner = _PromptFileRunner(outcomes=[(1, overloaded_payload())])
    with pytest.raises(RateLimitedError):
        run(
            CLIRequest(prompt="q", model=SONNET, system=_big_system(50_000)),
            binary="/x/claude",
            runner=runner,
        )
    assert runner.file_path is not None
    assert not runner.file_path.exists()


def test_prompt_file_is_removed_after_a_timeout() -> None:
    runner = _PromptFileRunner(raise_exc=subprocess.TimeoutExpired(cmd="claude", timeout=5))
    with pytest.raises(ClaudeCLIError, match="timed out"):
        run(
            CLIRequest(prompt="q", model=SONNET, system=_big_system(50_000)),
            binary="/x/claude",
            runner=runner,
            timeout_s=5,
        )
    assert runner.file_path is not None
    assert not runner.file_path.exists()


def test_prompt_file_is_removed_after_an_unexpected_exception() -> None:
    runner = _PromptFileRunner(raise_exc=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        run(
            CLIRequest(prompt="q", model=SONNET, system=_big_system(50_000)),
            binary="/x/claude",
            runner=runner,
        )
    assert runner.file_path is not None
    assert not runner.file_path.exists()


def test_system_prompt_above_the_hard_cap_is_rejected_before_any_call() -> None:
    runner = _PromptFileRunner()
    with pytest.raises(ValueError, match="cap"):
        run(
            CLIRequest(prompt="q", model=SONNET, system="a" * (MAX_SYSTEM_PROMPT_BYTES + 1)),
            binary="/x/claude",
            runner=runner,
        )
    assert runner.calls == []


def test_build_command_refuses_a_large_inline_system_prompt() -> None:
    request = CLIRequest(prompt="q", model=SONNET, system=_big_system(40_000))
    with pytest.raises(ValueError, match="system_prompt_file"):
        build_command("claude", request)
    command = build_command("claude", request, system_prompt_file=Path("/tmp/x/system.txt"))
    assert command[command.index("--system-prompt-file") + 1] == "/tmp/x/system.txt"


def test_large_system_prompt_is_cached_by_content_not_by_file_path(
    llm_settings: LLMSettings,
) -> None:
    runner = _PromptFileRunner()
    client = make_client(llm_settings, runner)
    request = CLIRequest(prompt="q", model=SONNET, system=_big_system(40_000))

    first = client.complete(request)
    second = client.complete(request)

    assert not first.cache_hit
    assert second.cache_hit
    assert first.key == second.key == cache_key(request, client.cli_version)
    assert len(runner.calls) == 1
