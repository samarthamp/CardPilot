from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from cardpilot.config import ModelRole, Settings


def test_defaults_load_from_the_yaml_file() -> None:
    settings = Settings()
    assert settings.llm.mode == "live"
    assert settings.llm.role("judge").model.startswith("claude-")


def test_environment_overrides_nested_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CARDPILOT_LLM__MAX_CONCURRENCY", "2")
    settings = Settings()
    assert settings.llm.max_concurrency == 2
    assert settings.llm.role("synthesis").model.startswith("claude-")  # YAML values survive


@pytest.mark.parametrize("alias", ["haiku", "sonnet", "opus", "claude-sonnet"])
def test_model_aliases_are_rejected(alias: str) -> None:
    with pytest.raises(ValidationError):
        ModelRole(model=alias)


def test_unknown_role_names_the_configured_ones() -> None:
    with pytest.raises(KeyError, match="configured roles"):
        Settings().llm.role("nope")


def test_dotenv_file_overrides_yaml_and_ignores_other_keys(tmp_path: Path) -> None:
    # Regression: the .env file used to be ignored, though the docs said it could override.
    env_file = tmp_path / ".env"
    env_file.write_text("NEO4J_PASSWORD=not-a-setting\nCARDPILOT_LLM__MAX_CONCURRENCY=4\n")
    settings = Settings(_env_file=env_file)  # type: ignore[call-arg]
    assert settings.llm.max_concurrency == 4


def test_environment_beats_the_dotenv_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("CARDPILOT_LLM__MAX_CONCURRENCY=4\n")
    monkeypatch.setenv("CARDPILOT_LLM__MAX_CONCURRENCY", "2")
    assert Settings(_env_file=env_file).llm.max_concurrency == 2  # type: ignore[call-arg]
