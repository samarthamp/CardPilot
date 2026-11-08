"""Versioned prompt files, loaded by name and version and rendered deterministically.

Each prompt is a file ``<name>.v<N>.md`` in this directory. An optional YAML front-matter block
(between ``---`` lines at the top) holds metadata such as a description and the declared
variables; it is not part of the prompt text. Placeholders are written ``{{ variable }}``, which
leaves JSON braces in a prompt untouched.

Rendering is a pure function of the file and the named variables: no timestamps, randomness or
environment. The same sub-step prompt is therefore byte-identical in every experiment arm that
uses it, so all of them hit one LLM cache entry. Put static shared context (schema
cards, few-shot banks, rubrics, instructions) in a system-prompt file and only the per-question
part in a user-prompt file: Claude's prompt cache then reuses the system prefix across calls.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

PROMPTS_DIR = Path(__file__).resolve().parent

_NAME = re.compile(r"[a-z][a-z0-9_]*")
_FILE = re.compile(r"(?P<name>[a-z][a-z0-9_]*)\.v(?P<version>[1-9][0-9]*)\.md")
_PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
_FRONT_MATTER = re.compile(r"\A---\n(?P<meta>.*?)\n---\n", re.DOTALL)


class PromptError(ValueError):
    """A prompt file is missing or malformed, or a render call does not match its variables."""


class PromptNotFoundError(PromptError, LookupError):
    """No file exists for the requested name and version."""


class MissingVariableError(PromptError):
    """A placeholder in the prompt was given no value."""


class UnexpectedVariableError(PromptError):
    """A value was given for a variable the prompt does not use (usually a typo)."""


@dataclass(frozen=True)
class Prompt:
    """One prompt version. ``sha256`` hashes ``text`` (UTF-8), the template without front matter."""

    name: str
    version: int
    text: str
    sha256: str
    variables: frozenset[str]
    metadata: Mapping[str, Any] = field(default_factory=dict, compare=False, hash=False)

    @property
    def id(self) -> str:
        """``<name>.v<N>``, for logs and ledgers."""
        return f"{self.name}.v{self.version}"

    def render(self, **variables: str) -> str:
        """Substitute every placeholder in one pass; values are inserted verbatim.

        Every placeholder needs a value and every value must be used. Values must be strings, so
        the caller decides how numbers and dates are formatted. A value that itself contains
        ``{{ x }}`` is not expanded again.
        """
        missing = self.variables - variables.keys()
        if missing:
            raise MissingVariableError(f"{self.id}: no value for {sorted(missing)}")
        extra = variables.keys() - self.variables
        if extra:
            raise UnexpectedVariableError(f"{self.id}: does not use {sorted(extra)}")
        for key, value in variables.items():
            if not isinstance(value, str):
                raise TypeError(f"{self.id}: variable {key!r} must be a str, got {type(value)}")
        return _PLACEHOLDER.sub(lambda match: variables[match.group(1)], self.text)


def render(prompt: Prompt, /, **variables: str) -> str:
    """Same as ``prompt.render(**variables)``."""
    return prompt.render(**variables)


def load_prompt(name: str, version: int, *, directory: Path | None = None) -> Prompt:
    """Load ``<name>.v<version>.md``. The version is always explicit, so a run is pinned."""
    if not _NAME.fullmatch(name):
        raise PromptError(f"invalid prompt name {name!r}: use lowercase letters, digits and _")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise PromptError(f"invalid prompt version {version!r}: use an integer >= 1")
    return _load(name, version, (directory or PROMPTS_DIR).resolve())


def available_prompts(*, directory: Path | None = None) -> dict[str, list[int]]:
    """Every prompt name in ``directory`` with its versions, in ascending order."""
    found: dict[str, list[int]] = {}
    for path in sorted((directory or PROMPTS_DIR).glob("*.v*.md")):
        if match := _FILE.fullmatch(path.name):
            found.setdefault(match["name"], []).append(int(match["version"]))
    return {name: sorted(versions) for name, versions in sorted(found.items())}


@lru_cache(maxsize=256)
def _load(name: str, version: int, directory: Path) -> Prompt:
    path = directory / f"{name}.v{version}.md"
    if not path.is_file():
        known = available_prompts(directory=directory).get(name, [])
        raise PromptNotFoundError(f"no prompt file {path.name} (versions on disk: {known})")
    raw = path.read_bytes().decode("utf-8-sig")  # tolerate a BOM
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")  # same bytes on every OS checkout
    metadata: dict[str, Any] = {}
    if match := _FRONT_MATTER.match(raw):
        loaded = yaml.safe_load(match["meta"]) or {}
        if not isinstance(loaded, dict):
            raise PromptError(f"{path.name}: front matter must be a mapping")
        metadata = loaded
        raw = raw[match.end() :]
    text = raw.strip("\n")
    if not text.strip():
        raise PromptError(f"{path.name}: the prompt text is empty")
    variables = frozenset(_PLACEHOLDER.findall(text))
    declared = metadata.get("variables")
    if declared is not None and set(declared) != variables:
        raise PromptError(
            f"{path.name}: front matter declares {sorted(declared)} "
            f"but the text uses {sorted(variables)}"
        )
    return Prompt(
        name=name,
        version=version,
        text=text,
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        variables=variables,
        metadata=MappingProxyType(metadata),  # shared via the lru_cache, so read-only
    )


__all__ = [
    "PROMPTS_DIR",
    "MissingVariableError",
    "Prompt",
    "PromptError",
    "PromptNotFoundError",
    "UnexpectedVariableError",
    "available_prompts",
    "load_prompt",
    "render",
]
