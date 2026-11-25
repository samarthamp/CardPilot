"""Agent contracts shared by every arm: the structured final answer and evidence ids.

**Structured final answer.** Every arm ends with one :class:`Answer`::

    {answer: str, value: number | list[str] | bool | str | null,
     citations: [evidence id], abstained: bool}

``value`` carries the machine-checkable part (an amount, a set of card names, a yes/no verdict,
an ISO date, a category), so most of the golden set is scored deterministically
(:mod:`cardpilot.evaluation.metrics`). :func:`answer_json_schema` is the ``--json-schema`` given to
the synthesis call; it is a plain, flat schema (no ``$defs``) and constant, so it is part of a
shared cache prefix.

**Evidence ids** name what a citation points at, one prefix
per store:

=========  ===============================  ================================================
store      form                             example
=========  ===============================  ================================================
vector     ``chunk:<chunk_id>``             ``chunk:rbi-cc-dc-directions-2025:structural:0042``
graph      ``kg:<label>:<key>``             ``kg:Clause:rbi-cc-dc-directions-2025#23(5)``
sql        ``sql:<table>:<primary key>``    ``sql:transactions:t0001234`` (or ``sql:query:<hash>``)
=========  ===============================  ================================================

The key is everything after the second colon (chunk ids themselves contain colons, and keys may
contain ``#`` and parentheses), so parsing splits on the first one or two colons only.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Final, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

Store = Literal["vector", "graph", "sql"]
STORES: Final[tuple[Store, ...]] = get_args(Store)

# Evidence-id prefix ↔ store.
PREFIX_TO_STORE: Final[dict[str, Store]] = {"chunk": "vector", "kg": "graph", "sql": "sql"}
STORE_TO_PREFIX: Final[dict[Store, str]] = {v: k for k, v in PREFIX_TO_STORE.items()}

# `<source_id>:<structural|fixed>:<ordinal 0000>` (ingest/chunk.py).
CHUNK_ID: Final = re.compile(
    r"(?P<source>[a-z0-9-]+):(?P<strategy>structural|fixed):(?P<ord>\d{4,})"
)
GRAPH_LABEL: Final = re.compile(r"[A-Z][A-Za-z0-9_]*")  # Neo4j node label, e.g. Clause, Card
SQL_TABLE: Final = re.compile(r"[a-z_][a-z0-9_]*")  # warehouse table, or `query`
_BAD_KEY: Final = re.compile(r"[\x00-\x1f\x7f]")  # control characters (incl. newlines)


class InvalidEvidenceIdError(ValueError):
    """A string that is not a well-formed evidence id."""


def _check_key(key: str, text: str) -> None:
    if not key or key != key.strip() or _BAD_KEY.search(key):
        raise InvalidEvidenceIdError(f"bad key in evidence id {text!r}")


@dataclass(frozen=True)
class EvidenceId:
    """A parsed evidence id. ``namespace`` is the graph label or SQL table (``None`` for chunks)."""

    store: Store
    namespace: str | None
    key: str

    def __post_init__(self) -> None:
        text = self.format()
        if self.store == "vector":
            if self.namespace is not None:
                raise InvalidEvidenceIdError(f"chunk ids have no namespace: {text!r}")
            if not CHUNK_ID.fullmatch(self.key):
                raise InvalidEvidenceIdError(f"bad chunk id in {text!r}")
            return
        pattern = GRAPH_LABEL if self.store == "graph" else SQL_TABLE
        if self.namespace is None or not pattern.fullmatch(self.namespace):
            what = "graph label" if self.store == "graph" else "SQL table"
            raise InvalidEvidenceIdError(f"bad {what} in evidence id {text!r}")
        _check_key(self.key, text)

    @property
    def prefix(self) -> str:
        return STORE_TO_PREFIX[self.store]

    @property
    def source_id(self) -> str | None:
        """The source document of a chunk id (``None`` for graph and SQL ids)."""
        if self.store != "vector":
            return None
        match = CHUNK_ID.fullmatch(self.key)
        return match["source"] if match else None

    def format(self) -> str:
        if self.namespace is None:
            return f"{self.prefix}:{self.key}"
        return f"{self.prefix}:{self.namespace}:{self.key}"

    def __str__(self) -> str:
        return self.format()

    @classmethod
    def parse(cls, text: str) -> EvidenceId:
        """Parse ``chunk:…`` / ``kg:<label>:…`` / ``sql:<table>:…``; raise if malformed."""
        prefix, sep, rest = text.partition(":")
        store = PREFIX_TO_STORE.get(prefix)
        if not sep or store is None:
            raise InvalidEvidenceIdError(f"unknown evidence-id prefix in {text!r}")
        if store == "vector":
            return cls("vector", None, rest)
        namespace, sep, key = rest.partition(":")
        if not sep:
            raise InvalidEvidenceIdError(f"evidence id {text!r} needs <namespace>:<key>")
        return cls(store, namespace, key)


def parse_evidence_id(text: str) -> EvidenceId:
    """Parse one evidence id; raises :class:`InvalidEvidenceIdError` (a ``ValueError``)."""
    return EvidenceId.parse(text)


def is_evidence_id(text: str) -> bool:
    try:
        EvidenceId.parse(text)
    except InvalidEvidenceIdError:
        return False
    return True


def format_evidence_id(store: Store, key: str, namespace: str | None = None) -> str:
    """Build (and validate) an id: ``format_evidence_id("graph", "hdfc-millennia", "Card")``."""
    return EvidenceId(store, namespace, key).format()


def chunk_evidence_id(chunk_id: str) -> str:
    return format_evidence_id("vector", chunk_id)


def kg_evidence_id(label: str, key: str) -> str:
    return format_evidence_id("graph", key, label)


def sql_evidence_id(table: str, key: str) -> str:
    return format_evidence_id("sql", key, table)


def store_of(text: str) -> Store:
    """The store an evidence id belongs to (validates the id)."""
    return EvidenceId.parse(text).store


def split_evidence_ids(ids: Iterable[str]) -> tuple[list[EvidenceId], list[str]]:
    """Parse ids, keeping order: (well-formed ids, malformed strings)."""
    valid: list[EvidenceId] = []
    invalid: list[str] = []
    for text in ids:
        try:
            valid.append(EvidenceId.parse(text))
        except InvalidEvidenceIdError:
            invalid.append(text)
    return valid, invalid


def stores_of(ids: Iterable[str]) -> set[Store]:
    """The stores a set of (well-formed) evidence ids comes from; malformed ids are ignored."""
    valid, _ = split_evidence_ids(ids)
    return {e.store for e in valid}


# ---------------------------------------------------------------------------------------------
# Structured final answer
# ---------------------------------------------------------------------------------------------

# Order matters for Pydantic's smart union only on ties; exact JSON types always win
# (true → bool, 3 → int, 3.5 → float, "3" → str).
AnswerValue = bool | int | float | list[str] | str | None


class Answer(BaseModel):
    """The structured final answer every arm returns."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(description="The answer in plain language, for the user.")
    value: AnswerValue = Field(
        default=None,
        description=(
            "The machine-checkable core of the answer: a number (amounts in rupees, rates in "
            "percent), a list of names, true/false, an ISO date (YYYY-MM-DD) or a short "
            "category; null when the answer is purely explanatory or abstained."
        ),
    )
    citations: list[str] = Field(
        default_factory=list,
        description="Evidence ids of the passages, graph nodes or rows the answer relies on.",
    )
    abstained: bool = Field(
        default=False,
        description="True when the evidence does not answer the question (or it is out of scope).",
    )

    @classmethod
    def abstain(cls, reason: str, citations: Iterable[str] = ()) -> Answer:
        return cls(answer=reason, value=None, citations=list(citations), abstained=True)

    def parsed_citations(self) -> tuple[list[EvidenceId], list[str]]:
        """(well-formed citations, malformed ones)."""
        return split_evidence_ids(self.citations)


def answer_json_schema() -> dict[str, Any]:
    """``--json-schema`` for the final answer: flat, every field required, no extra fields.

    Hand-written rather than ``Answer.model_json_schema()`` so it stays constant across Pydantic
    versions (it is part of the cached prompt prefix) and uses only the core JSON-schema
    keywords structured output supports. A test checks it against :class:`Answer`.
    """
    return {
        "type": "object",
        "properties": {
            "answer": {"type": "string", "description": Answer.model_fields["answer"].description},
            "value": {
                "anyOf": [
                    {"type": "number"},
                    {"type": "boolean"},
                    {"type": "string"},
                    {"type": "array", "items": {"type": "string"}},
                    {"type": "null"},
                ],
                "description": Answer.model_fields["value"].description,
            },
            "citations": {
                "type": "array",
                "items": {"type": "string"},
                "description": Answer.model_fields["citations"].description,
            },
            "abstained": {
                "type": "boolean",
                "description": Answer.model_fields["abstained"].description,
            },
        },
        "required": ["answer", "value", "citations", "abstained"],
        "additionalProperties": False,
    }
