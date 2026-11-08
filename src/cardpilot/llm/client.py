"""LLM client: cache lookup, live call (concurrency limit, backoff), ledger entry."""

from __future__ import annotations

import logging
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cardpilot.config import LLMSettings, resolve_path
from cardpilot.llm import claude_cli
from cardpilot.llm.cache import ResponseCache, cache_key
from cardpilot.llm.claude_cli import (
    CLIRequest,
    CLIResponse,
    QuotaExhaustedError,
    RateLimitedError,
    Runner,
    TokenUsage,
)
from cardpilot.llm.ledger import LedgerEntry, UsageLedger

log = logging.getLogger(__name__)


class QuotaPausedError(RuntimeError):
    """Rate limits outlasted the backoff budget. Stop the run now and resume it later."""


def _fmt(moment: datetime | None) -> str:
    return moment.astimezone().strftime("%Y-%m-%d %H:%M %Z") if moment else "an unknown time"


class ReplayMissError(RuntimeError):
    """Replay mode serves cached responses only, and this request has none."""


@dataclass(frozen=True)
class LLMResult:
    response: CLIResponse
    cache_hit: bool
    key: str


class LLMClient:
    """Thread-safe entry point for every model call in the project.

    In ``live`` mode a cache miss calls the CLI. In ``replay`` mode (used in CI) the CLI is never
    called and a miss raises ReplayMissError. Every request, hit or miss, is written to the usage
    ledger.
    """

    def __init__(
        self,
        settings: LLMSettings,
        *,
        runner: Runner = subprocess.run,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        binary: str | None = None,
        cli_version: str | None = None,
        run_id: str | None = None,
    ) -> None:
        self.settings = settings
        self.cache = ResponseCache(resolve_path(settings.cache_path))
        self.ledger = UsageLedger(resolve_path(settings.ledger_dir), run_id=run_id)
        self._runner = runner
        self._sleep = sleep
        self._clock = clock
        self._slots = threading.BoundedSemaphore(settings.max_concurrency)
        if settings.mode == "replay":
            self.binary = binary or ""
            self.cli_version = cli_version or self._recorded_cli_version()
        else:
            self.binary = binary or claude_cli.resolve_binary(settings.binary)
            self.cli_version = cli_version or claude_cli.cli_version(self.binary)

    def request_for(
        self,
        role: str,
        prompt: str,
        *,
        system: str | None = None,
        json_schema: Mapping[str, Any] | None = None,
    ) -> CLIRequest:
        """Build a request with the model and effort configured for ``role``."""
        spec = self.settings.role(role)
        return CLIRequest(
            prompt=prompt,
            model=spec.model,
            effort=spec.effort,
            system=system or claude_cli.DEFAULT_SYSTEM_PROMPT,
            json_schema=json_schema,
        )

    def complete(
        self,
        request: CLIRequest,
        *,
        role: str | None = None,
        use_cache: bool = True,
        cwd: Path | None = None,
        sealing_flags: Sequence[str] = claude_cli.SEALING_FLAGS,
    ) -> LLMResult:
        """Answer from the cache when possible, otherwise call the CLI.

        ``use_cache=False`` bypasses the cache in both directions. Use it for diagnostic calls
        whose output depends on more than the request, such as a custom ``cwd`` or
        ``sealing_flags``.
        """
        key = cache_key(request, self.cli_version)
        started = time.monotonic()
        if use_cache:
            cached = self.cache.get(key)
            if cached is not None:
                self._record(request, role, key, started, response=cached, cache_hit=True)
                return LLMResult(cached, cache_hit=True, key=key)
        if self.settings.mode == "replay":
            raise ReplayMissError(f"no cached response for {request.model} request {key[:12]}")
        try:
            response = self._call_with_backoff(request, cwd=cwd, sealing_flags=sealing_flags)
        except Exception as exc:
            self._record(request, role, key, started, error=f"{type(exc).__name__}: {exc}")
            raise
        if use_cache:
            self.cache.put(key, response, cli_version=self.cli_version)
        self._record(request, role, key, started, response=response, cache_hit=False)
        return LLMResult(response, cache_hit=False, key=key)

    def _call_with_backoff(
        self, request: CLIRequest, *, cwd: Path | None, sealing_flags: Sequence[str]
    ) -> CLIResponse:
        backoff = self.settings.backoff
        delay, waited, reset_waits = backoff.initial_s, 0.0, 0
        while True:
            try:
                with self._slots:
                    return claude_cli.run(
                        request,
                        binary=self.binary,
                        timeout_s=self.settings.timeout_s,
                        runner=self._runner,
                        cwd=cwd,
                        sealing_flags=sealing_flags,
                    )
            except QuotaExhaustedError as exc:
                resets_at = self._reset_time(exc)
                wait = self._seconds_until(resets_at)
                if wait is None:  # no usable reset time: treat it like any other rate limit
                    delay, waited = self._backoff_or_pause(exc, delay, waited)
                    continue
                if (
                    not backoff.wait_for_reset
                    or wait > backoff.max_reset_wait_s
                    or reset_waits >= backoff.max_reset_waits
                ):
                    raise QuotaPausedError(
                        f"usage limit reached; it resets at {_fmt(resets_at)}. "
                        f"Resume the run after that ({exc})"
                    ) from exc
                log.warning(
                    "Usage limit reached (%s). Sleeping %.0f min until it resets at %s.",
                    exc,
                    wait / 60,
                    _fmt(resets_at),
                )
                self._sleep(wait)
                reset_waits += 1
                delay, waited = backoff.initial_s, 0.0
            except RateLimitedError as exc:
                delay, waited = self._backoff_or_pause(exc, delay, waited)

    def _reset_time(self, exc: QuotaExhaustedError) -> datetime | None:
        """When the usage window reopens, anchored to this client's clock.

        A bare clock time ("resets 7:10pm") means today or tomorrow depending on "now", so it is
        re-read here with the same clock that measures the wait. The exception's own value (read
        with the system clock) is the fallback, e.g. when the time was only in stderr.
        """
        return claude_cli.parse_reset_time(str(exc), now=self._clock()) or exc.resets_at

    def _seconds_until(self, resets_at: datetime | None) -> float | None:
        """Seconds to sleep before the usage window reopens; None if the time is unknown or past."""
        if resets_at is None:
            return None
        remaining = (resets_at - self._clock()).total_seconds()
        if remaining <= 0:
            return None
        return remaining + self.settings.backoff.reset_margin_s

    def _backoff_or_pause(
        self, exc: RateLimitedError, delay: float, waited: float
    ) -> tuple[float, float]:
        """Sleep for one exponential-backoff step, or pause the run if the budget is spent."""
        backoff = self.settings.backoff
        if waited + delay > backoff.max_total_s:
            raise QuotaPausedError(
                f"still rate-limited after waiting {waited:.0f}s; resume later ({exc})"
            ) from exc
        log.warning("Rate-limited (%s). Waiting %.0fs before retrying.", exc, delay)
        self._sleep(delay)
        return min(delay * 2, backoff.max_s), waited + delay

    def _recorded_cli_version(self) -> str:
        versions = self.cache.recorded_cli_versions()
        if len(versions) != 1:
            raise ReplayMissError(
                f"replay needs a cache recorded with exactly one CLI version, found {versions}"
            )
        return versions[0]

    def _record(
        self,
        request: CLIRequest,
        role: str | None,
        key: str,
        started: float,
        *,
        response: CLIResponse | None = None,
        cache_hit: bool = False,
        error: str | None = None,
    ) -> None:
        usage = response.usage if response is not None else TokenUsage()
        self.ledger.record(
            LedgerEntry(
                run_id=self.ledger.run_id,
                role=role,
                model=request.model,
                effort=request.effort,
                cache_hit=cache_hit,
                key=key,
                cli_version=self.cli_version,
                input_tokens=usage.input,
                output_tokens=usage.output,
                cache_read_tokens=usage.cache_read,
                cache_creation_tokens=usage.cache_creation,
                models_seen=sorted(response.usage_by_model) if response is not None else [],
                notional_cost_usd=response.notional_cost_usd if response is not None else 0.0,
                cli_duration_ms=response.duration_ms if response is not None else 0,
                num_turns=response.num_turns if response is not None else 0,
                wall_ms=round((time.monotonic() - started) * 1000),
                error=error,
            )
        )
