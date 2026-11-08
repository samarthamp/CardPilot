"""Sealed subprocess wrapper around the Claude Code CLI in headless mode (``claude -p``).

Every call follows the same rules:

* ``ANTHROPIC_API_KEY`` never reaches the child process, because it would switch billing from
  the subscription to the pay-per-token API. The parent Claude Code session's variables are
  scrubbed too, so the child runs standalone.
* The call is sealed: no built-in tools, settings files, MCP servers, skills, plugins, hooks or
  CLAUDE.md files. It runs from an empty directory, so no project memory is picked up.
* The prompt goes in on stdin, since long prompts would hit OS argument-length limits. A system
  prompt is always passed, so it replaces Claude Code's default one. A large system prompt goes
  through a private temporary file (``--system-prompt-file``) instead of an argv string.
* The usage report must name the requested model; anything else is an error.
"""

from __future__ import annotations

import calendar
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DEFAULT_SYSTEM_PROMPT = "You are a precise assistant. Follow the user's instructions exactly."

SCRUBBED_ENV_VARS: frozenset[str] = frozenset(
    {
        "ANTHROPIC_API_KEY",
        "CLAUDECODE",
        "CLAUDE_CODE_SESSION_ID",
        "CLAUDE_CODE_ENTRYPOINT",
        "CLAUDE_CODE_EXECPATH",
        "CLAUDE_CODE_MESSAGING_SOCKET",
        "CLAUDE_CODE_MESSAGING_TOKEN",
        "CLAUDE_CODE_CHILD_SESSION",
        "CLAUDE_CODE_SESSION_ATTENDED",
        "CLAUDE_PID",
        "CLAUDE_EFFORT",
    }
)

# Set in the child process:
# * DISABLE_AUTOUPDATER keeps the CLI version fixed during experiments (it is in the cache key).
# * CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC stops an auxiliary model request that otherwise
#   re-reads the whole prompt uncached on every call (measured: ~50% of input, 29% of cost).
CHILD_ENV_OVERRIDES: Mapping[str, str] = {
    "DISABLE_AUTOUPDATER": "1",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
}

BASE_SEALING_FLAGS: tuple[str, ...] = (
    *("--tools", ""),  # plain completion: no built-in tools
    *("--setting-sources", ""),  # ignore user, project and local settings files
    "--strict-mcp-config",  # no MCP servers
    "--disable-slash-commands",  # no skills or slash commands
    "--no-session-persistence",  # nothing written to session history
)
# --setting-sources is documented for settings files only. --safe-mode explicitly disables CLAUDE.md
# files, plugins and hooks while keeping subscription (OAuth) auth (--bare would too, but needs an
# API key). It is defence in depth: the smoke test's canary checks the seal on every run.
SEALING_FLAGS: tuple[str, ...] = (*BASE_SEALING_FLAGS, "--safe-mode")

# Up to this many UTF-8 bytes the system prompt travels as an argv string (--system-prompt), as it
# always has. Linux caps a single argv string at 128 KiB (MAX_ARG_STRLEN), so anything larger goes
# through a private temporary file (--system-prompt-file). The cache key depends only on the text,
# so the switch does not invalidate cached responses.
SYSTEM_PROMPT_FILE_THRESHOLD_BYTES = 32 * 1024
# Hard cap on the system prompt (UTF-8 bytes): ~2 MB is far beyond any model's context window, so
# a larger prompt is a bug upstream rather than something to send.
MAX_SYSTEM_PROMPT_BYTES = 2_000_000
_SYSTEM_PROMPT_FILE_NAME = "system-prompt.txt"

_RATE_LIMITED = re.compile(
    r"usage limit|session limit|weekly limit|hit your .{0,40}limit|limit reached|rate.?limit"
    r"|overloaded|too many requests|\b429\b|\b529\b",
    re.IGNORECASE,
)
# Subscription usage windows (e.g. "You've hit your session limit · resets 7:10pm
# (Europe/Bucharest)"). Unlike a transient 429/529, these last until the stated reset time.
_QUOTA_WINDOW = re.compile(
    r"usage limit reached|session limit|weekly limit|hit your .{0,40}limit", re.IGNORECASE
)
_RESET_EPOCH = re.compile(r"\|(\d{10})\b")
_RESET_CLOCK = re.compile(
    r"resets\s+(?:(?P<month>[A-Z][a-z]{2})[a-z]*\s+(?P<day>\d{1,2}),?\s+(?:at\s+)?)?"
    r"(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<ampm>am|pm)"
    r"(?:\s*\((?P<tz>[A-Za-z_]+(?:/[A-Za-z_+-]+)*)\))?",
    re.IGNORECASE,
)
_MONTHS = {m: i for i, m in enumerate(calendar.month_abbr) if m}
_VERSION = re.compile(r"\d+\.\d+\.\d+")
_CODE_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")
_EXTENSION_BINARIES = (
    ".vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude",
    ".vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude",
)

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


class ClaudeCLIError(RuntimeError):
    """The CLI failed or reported an error result."""


class RateLimitedError(ClaudeCLIError):
    """A usage-limit, rate-limit or overload error. Safe to retry after waiting."""


class QuotaExhaustedError(RateLimitedError):
    """The subscription's usage window is used up. Retrying only helps after ``resets_at``
    (None when the message gave no parseable reset time)."""

    def __init__(self, message: str, resets_at: datetime | None = None) -> None:
        super().__init__(message)
        self.resets_at = resets_at


class ModelMismatchError(ClaudeCLIError):
    """The usage report does not include the model that was requested."""


class BinaryNotFoundError(ClaudeCLIError):
    """No Claude Code CLI binary could be found."""


@dataclass(frozen=True)
class CLIRequest:
    """One headless completion. Setting ``json_schema`` turns on structured output."""

    prompt: str
    model: str
    system: str = DEFAULT_SYSTEM_PROMPT
    json_schema: Mapping[str, Any] | None = None
    effort: str | None = None


@dataclass(frozen=True)
class TokenUsage:
    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_creation: int = 0

    @property
    def total_input(self) -> int:
        return self.input + self.cache_read + self.cache_creation

    @property
    def total(self) -> int:
        return self.total_input + self.output

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input=self.input + other.input,
            output=self.output + other.output,
            cache_read=self.cache_read + other.cache_read,
            cache_creation=self.cache_creation + other.cache_creation,
        )


@dataclass(frozen=True)
class CLIResponse:
    """The parsed result of one call.

    ``model`` is the model that answered, as named in the usage report. ``notional_cost_usd`` is
    the CLI's list-price estimate, not a charge.
    """

    text: str
    structured: Any
    model: str
    usage_by_model: dict[str, TokenUsage] = field(default_factory=dict)
    notional_cost_usd: float = 0.0
    duration_ms: int = 0
    num_turns: int = 1  # 2 when --json-schema adds its structured-output round trip

    @property
    def usage(self) -> TokenUsage:
        total = TokenUsage()
        for usage in self.usage_by_model.values():
            total = total + usage
        return total

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CLIResponse:
        return cls(
            text=data["text"],
            structured=data.get("structured"),
            model=data["model"],
            usage_by_model={
                model: TokenUsage(**usage) for model, usage in data["usage_by_model"].items()
            },
            notional_cost_usd=float(data.get("notional_cost_usd", 0.0)),
            duration_ms=int(data.get("duration_ms", 0)),
            num_turns=int(data.get("num_turns", 1)),
        )


def build_command(
    binary: str,
    request: CLIRequest,
    *,
    sealing_flags: Sequence[str] = SEALING_FLAGS,
    system_prompt_file: Path | None = None,
) -> list[str]:
    """The argv for one call. The prompt is not in it; it goes on stdin.

    A system prompt above SYSTEM_PROMPT_FILE_THRESHOLD_BYTES must already be written to
    ``system_prompt_file`` (``run`` does this); it is then passed by path, not as text.
    """
    size = _system_prompt_bytes(request.system)
    command = [binary, "-p", "--output-format", "json", "--model", request.model, *sealing_flags]
    # Either flag replaces Claude Code's default system prompt.
    if system_prompt_file is not None:
        command += ["--system-prompt-file", str(system_prompt_file)]
    elif size > SYSTEM_PROMPT_FILE_THRESHOLD_BYTES:
        raise ValueError(
            f"system prompt is {size} bytes, above the {SYSTEM_PROMPT_FILE_THRESHOLD_BYTES}-byte "
            "argv threshold: pass it as system_prompt_file (claude_cli.run does this)"
        )
    else:
        command += ["--system-prompt", request.system]
    if request.json_schema is not None:
        schema = json.dumps(request.json_schema, sort_keys=True, separators=(",", ":"))
        command += ["--json-schema", schema]
    if request.effort is not None:
        command += ["--effort", request.effort]
    command.append("-")  # read the prompt from stdin
    return command


def _system_prompt_bytes(system: str) -> int:
    size = len(system.encode("utf-8"))
    if size > MAX_SYSTEM_PROMPT_BYTES:
        raise ValueError(
            f"system prompt is {size} bytes (UTF-8), above the {MAX_SYSTEM_PROMPT_BYTES}-byte "
            "cap; trim the shared context"
        )
    return size


@contextmanager
def system_prompt_file(system: str) -> Iterator[Path | None]:
    """A private temporary file holding a large system prompt, or None for a small one.

    The file lives in its own fresh directory (mode 0700, unique name) under the system temp dir,
    never in the sandbox working directory, is written byte-for-byte as UTF-8 with mode 0600, and
    is deleted when the block exits, whether the call succeeded, failed or timed out.
    """
    if _system_prompt_bytes(system) <= SYSTEM_PROMPT_FILE_THRESHOLD_BYTES:
        yield None
        return
    with tempfile.TemporaryDirectory(prefix="cardpilot-system-prompt-") as directory:
        path = Path(directory) / _SYSTEM_PROMPT_FILE_NAME
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(system.encode("utf-8"))
        yield path


def child_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment for a child CLI process: scrubbed, plus the version pin."""
    source = os.environ if base is None else base
    env = {key: value for key, value in source.items() if key not in SCRUBBED_ENV_VARS}
    env.update(CHILD_ENV_OVERRIDES)
    return env


def sandbox_dir() -> Path:
    """An empty working directory outside any project, so no CLAUDE.md or memory is found."""
    path = Path(tempfile.gettempdir()) / "cardpilot-claude-sandbox"
    path.mkdir(exist_ok=True)
    return path


def resolve_binary(configured: str = "claude") -> str:
    """Locate the CLI.

    Search order: an explicit path, then ``PATH``, then ``~/.local/bin``, then the newest copy
    bundled with the VS Code extension. The last one is a fallback only: its path changes when
    the extension updates, which changes the CLI version and therefore every cache key.
    """
    if os.sep in configured or configured.startswith("~"):
        explicit = Path(configured).expanduser()
        if explicit.is_file():
            return str(explicit)
        raise BinaryNotFoundError(f"Claude Code CLI not found at {explicit}")
    if found := shutil.which(configured):
        return found
    local = Path.home() / ".local" / "bin" / configured
    if local.is_file():
        return str(local)
    bundled = [path for pattern in _EXTENSION_BINARIES for path in Path.home().glob(pattern)]
    if bundled:
        return str(max(bundled, key=_extension_version))
    raise BinaryNotFoundError(
        "Claude Code CLI not found: install it (https://claude.ai/install.sh) "
        "or set CARDPILOT_LLM__BINARY to its path"
    )


def _extension_version(binary: Path) -> tuple[int, ...]:
    # .../anthropic.claude-code-2.1.301-linux-x64/resources/native-binary/claude
    match = _VERSION.search(binary.parts[-4])
    return tuple(int(part) for part in match.group().split(".")) if match else (0,)


@lru_cache(maxsize=8)
def cli_version(binary: str) -> str:
    """The CLI's version string (e.g. ``2.1.301``), which is part of every cache key."""
    completed = subprocess.run(
        [binary, "--version"],
        capture_output=True,
        text=True,
        env=child_env(),
        timeout=60,
        check=False,
    )
    match = _VERSION.search(completed.stdout)
    if completed.returncode != 0 or match is None:
        raise ClaudeCLIError(f"could not read the CLI version: {completed.stderr.strip()[-500:]}")
    return match.group()


def run(
    request: CLIRequest,
    *,
    binary: str,
    timeout_s: int = 600,
    runner: Runner = subprocess.run,
    cwd: Path | None = None,
    sealing_flags: Sequence[str] = SEALING_FLAGS,
) -> CLIResponse:
    """Make one sealed call. Raises RateLimitedError, ModelMismatchError or ClaudeCLIError."""
    with system_prompt_file(request.system) as prompt_file:
        command = build_command(
            binary, request, sealing_flags=sealing_flags, system_prompt_file=prompt_file
        )
        try:
            completed = runner(
                command,
                input=request.prompt,
                capture_output=True,
                text=True,
                env=child_env(),
                cwd=str(cwd or sandbox_dir()),
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ClaudeCLIError(f"claude timed out after {timeout_s}s") from exc
    return parse_result(
        completed.returncode,
        completed.stdout,
        completed.stderr,
        requested_model=request.model,
        structured=request.json_schema is not None,
    )


def parse_result(
    returncode: int, stdout: str, stderr: str, *, requested_model: str, structured: bool
) -> CLIResponse:
    """Turn the CLI's ``--output-format json`` result into a CLIResponse, or raise."""
    payload = _load_json_object(stdout)
    text = str(payload.get("result") or "")
    if returncode != 0 or not payload or payload.get("is_error"):
        detail = text or stderr.strip()[-2000:] or f"exit code {returncode}"
        if _QUOTA_WINDOW.search(detail) or _QUOTA_WINDOW.search(stderr):
            raise QuotaExhaustedError(detail, resets_at=parse_reset_time(f"{detail} {stderr}"))
        if _RATE_LIMITED.search(detail) or _RATE_LIMITED.search(stderr):
            raise RateLimitedError(detail)
        raise ClaudeCLIError(detail)

    usage = {
        model: _token_usage(entry) for model, entry in (payload.get("modelUsage") or {}).items()
    }
    answered_by = next((model for model in usage if _same_model(model, requested_model)), None)
    if answered_by is None:
        reported = sorted(usage) or "no usage"
        raise ModelMismatchError(f"requested {requested_model}, usage report shows {reported}")

    data: Any = None
    if structured:
        data = payload.get("structured_output")
        if data is None:
            data = _load_json_value(text)
        if data is None:
            raise ClaudeCLIError("structured output was requested but none was returned")
    return CLIResponse(
        text=text,
        structured=data,
        model=answered_by,
        usage_by_model=usage,
        notional_cost_usd=float(payload.get("total_cost_usd") or 0.0),
        duration_ms=int(payload.get("duration_ms") or 0),
        num_turns=int(payload.get("num_turns") or 1),
    )


def parse_reset_time(message: str, now: datetime | None = None) -> datetime | None:
    """When a usage window resets, from a CLI limit message; None if it names no time.

    Handles ``...limit reached|1762600000`` (epoch seconds), ``resets 7:10pm (Europe/Bucharest)``
    and ``resets Nov 24, 9am (Asia/Kolkata)``. A bare clock time already past today means
    tomorrow. Without a valid time zone the machine's local zone is assumed.
    """
    current = now or datetime.now(UTC)
    if epoch := _RESET_EPOCH.search(message):
        return datetime.fromtimestamp(int(epoch.group(1)), UTC)
    match = _RESET_CLOCK.search(message)
    if match is None:
        return None
    try:
        zone = ZoneInfo(match["tz"]) if match["tz"] else None
    except (ZoneInfoNotFoundError, ValueError):
        zone = None
    local_now = current.astimezone(zone) if zone else current.astimezone()
    hour = int(match["hour"]) % 12 + (12 if match["ampm"].lower() == "pm" else 0)
    minute = int(match["minute"] or 0)
    if not (0 <= hour < 24 and 0 <= minute < 60):
        return None
    if match["month"]:
        month = _MONTHS.get(match["month"][:3].title())
        if month is None:
            return None
        try:
            reset = local_now.replace(
                month=month,
                day=int(match["day"]),
                hour=hour,
                minute=minute,
                second=0,
                microsecond=0,
            )
        except ValueError:
            return None
        if reset < local_now - timedelta(days=1):
            reset = reset.replace(year=reset.year + 1)
    else:
        reset = local_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if reset <= local_now:
            reset += timedelta(days=1)
    return reset.astimezone(UTC)


def _load_json_object(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    for candidate in [text, *reversed(text.splitlines())] if text else []:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return {}


def _load_json_value(text: str) -> Any:
    try:
        return json.loads(_CODE_FENCE.sub("", text.strip()))
    except json.JSONDecodeError:
        return None


def _same_model(reported: str, requested: str) -> bool:
    # Accept an exact match or a dated snapshot of it, never a different model that shares a prefix.
    return (
        reported == requested
        or re.fullmatch(re.escape(requested) + r"-\d{8}", reported) is not None
    )


def _token_usage(entry: Mapping[str, Any]) -> TokenUsage:
    return TokenUsage(
        input=int(entry.get("inputTokens", 0)),
        output=int(entry.get("outputTokens", 0)),
        cache_read=int(entry.get("cacheReadInputTokens", 0)),
        cache_creation=int(entry.get("cacheCreationInputTokens", 0)),
    )
