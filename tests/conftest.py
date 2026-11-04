from __future__ import annotations

from pathlib import Path

import pytest

from cardpilot.config import BackoffSettings, LLMSettings, ModelRole


@pytest.fixture
def llm_settings(tmp_path: Path) -> LLMSettings:
    """Live-mode settings with the cache and ledger in a temporary directory and short backoff."""
    return LLMSettings(
        binary="claude",
        mode="live",
        max_concurrency=2,
        timeout_s=30,
        cache_path=tmp_path / "cache.sqlite",
        ledger_dir=tmp_path / "ledger",
        backoff=BackoffSettings(initial_s=1, max_s=4, max_total_s=10),
        roles={
            "router": ModelRole(model="claude-sonnet-5-5", effort="low"),
            "cheap": ModelRole(model="claude-haiku-5-5"),
        },
    )
