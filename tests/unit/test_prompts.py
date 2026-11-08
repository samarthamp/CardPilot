from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from cardpilot.agent.prompts import (
    MissingVariableError,
    Prompt,
    PromptError,
    PromptNotFoundError,
    UnexpectedVariableError,
    available_prompts,
    load_prompt,
    render,
)
from cardpilot.llm.cache import cache_key
from cardpilot.llm.claude_cli import CLIRequest

OPUS = "claude-opus-5-5"


def _write(directory: Path, name: str, content: str | bytes) -> Path:
    path = directory / name
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


def test_load_strips_front_matter_and_hashes_the_text(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "router.v2.md",
        "---\ndescription: test\nvariables: [question]\n---\nRoute: {{ question }}\n",
    )
    prompt = load_prompt("router", 2, directory=tmp_path)

    assert prompt.id == "router.v2"
    assert prompt.text == "Route: {{ question }}"
    assert prompt.variables == frozenset({"question"})
    assert prompt.metadata["description"] == "test"
    assert prompt.sha256 == hashlib.sha256(prompt.text.encode("utf-8")).hexdigest()


def test_front_matter_is_optional(tmp_path: Path) -> None:
    _write(tmp_path, "plain.v1.md", "Just text.\n")
    prompt = load_prompt("plain", 1, directory=tmp_path)
    assert prompt.text == "Just text."
    assert prompt.variables == frozenset()
    assert prompt.render() == "Just text."


def test_line_endings_and_bom_do_not_change_the_hash(tmp_path: Path) -> None:
    unix, windows = tmp_path / "unix", tmp_path / "windows"
    unix.mkdir()
    windows.mkdir()
    _write(unix, "p.v1.md", b"Line one\nLine {{ x }}\n")
    _write(windows, "p.v1.md", b"\xef\xbb\xbfLine one\r\nLine {{ x }}\r\n")
    unix_prompt = load_prompt("p", 1, directory=unix)
    assert unix_prompt.sha256 == load_prompt("p", 1, directory=windows).sha256


def test_render_substitutes_named_variables_and_leaves_json_braces(tmp_path: Path) -> None:
    _write(tmp_path, "p.v1.md", 'Q: {{question}}\nReturn {"answer": "..."} for {{ question }}.')
    prompt = load_prompt("p", 1, directory=tmp_path)
    assert prompt.render(question="Fee?") == 'Q: Fee?\nReturn {"answer": "..."} for Fee?.'
    assert render(prompt, question="Fee?") == prompt.render(question="Fee?")


def test_render_does_not_expand_placeholders_inside_values(tmp_path: Path) -> None:
    _write(tmp_path, "p.v1.md", "{{ a }} / {{ b }}")
    prompt = load_prompt("p", 1, directory=tmp_path)
    assert prompt.render(a="{{ b }}", b="B") == "{{ b }} / B"


def test_render_requires_every_variable(tmp_path: Path) -> None:
    _write(tmp_path, "p.v1.md", "{{ question }} {{ evidence }}")
    prompt = load_prompt("p", 1, directory=tmp_path)
    with pytest.raises(MissingVariableError, match="evidence"):
        prompt.render(question="q")


def test_render_rejects_unused_variables(tmp_path: Path) -> None:
    _write(tmp_path, "p.v1.md", "{{ question }}")
    prompt = load_prompt("p", 1, directory=tmp_path)
    with pytest.raises(UnexpectedVariableError, match="questoin"):
        prompt.render(question="q", questoin="typo")


def test_render_rejects_non_string_values(tmp_path: Path) -> None:
    _write(tmp_path, "p.v1.md", "{{ amount }}")
    prompt = load_prompt("p", 1, directory=tmp_path)
    with pytest.raises(TypeError):
        prompt.render(amount=1.5)  # type: ignore[arg-type]


def test_missing_file_and_bad_names_are_errors(tmp_path: Path) -> None:
    _write(tmp_path, "p.v1.md", "x")
    with pytest.raises(PromptNotFoundError, match=r"\[1\]"):
        load_prompt("p", 2, directory=tmp_path)
    with pytest.raises(PromptError):
        load_prompt("../etc/passwd", 1, directory=tmp_path)
    with pytest.raises(PromptError):
        load_prompt("p", 0, directory=tmp_path)


def test_declared_variables_must_match_the_text(tmp_path: Path) -> None:
    _write(tmp_path, "p.v1.md", "---\nvariables: [question]\n---\n{{ question }} {{ extra }}")
    with pytest.raises(PromptError, match="declares"):
        load_prompt("p", 1, directory=tmp_path)


def test_available_prompts_lists_versions(tmp_path: Path) -> None:
    for name in ("a.v1.md", "a.v3.md", "b.v1.md", "notes.md"):
        _write(tmp_path, name, "x")
    assert available_prompts(directory=tmp_path) == {"a": [1, 3], "b": [1]}


def test_the_shipped_synthesis_prompts_load() -> None:
    system = load_prompt("synthesis_system", 1)
    user = load_prompt("synthesis", 1)
    assert system.variables == frozenset()
    assert user.variables == frozenset({"question", "evidence"})
    shipped = available_prompts()
    assert 1 in shipped["synthesis"]
    assert 1 in shipped["synthesis_system"]


def _synthesis_request(question: str, evidence: str) -> CLIRequest:
    system: Prompt = load_prompt("synthesis_system", 1)
    user = load_prompt("synthesis", 1)
    return CLIRequest(
        prompt=user.render(question=question, evidence=evidence),
        model=OPUS,
        system=system.render(),
        effort="medium",
    )


def _arm_a3_sql_only(question: str, sql_rows: str) -> CLIRequest:
    # Arm-specific retrieval happens before this point; the synthesis sub-step is shared.
    return _synthesis_request(question, sql_rows)


def _arm_a5_llm_router(question: str, sql_rows: str) -> CLIRequest:
    # The router picked SQL only for this question, so the evidence matches A3's.
    return _synthesis_request(question, sql_rows)


def test_two_arms_rendering_the_same_sub_step_share_one_cache_key() -> None:
    question = "What was my total fuel spend in March?"
    evidence = '<data source="sql:q17">total_fuel_inr = 4,512.00</data>'

    a3 = _arm_a3_sql_only(question, evidence)
    a5 = _arm_a5_llm_router(question, evidence)

    assert a3 == a5
    assert cache_key(a3, "2.1.326") == cache_key(a5, "2.1.326")
    other = _arm_a5_llm_router("What was my total dining spend in March?", evidence)
    assert cache_key(other, "2.1.326") != cache_key(a3, "2.1.326")
    assert other.system == a3.system  # the shared system prefix is what the prompt cache reuses
