"""Typed settings: configs/default.yaml, overridden by CARDPILOT_* environment variables.

Nested keys use a double underscore, e.g. ``CARDPILOT_LLM__MAX_CONCURRENCY=2``.
"""

from __future__ import annotations

import re
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"

Effort = Literal["low", "medium", "high", "xhigh", "max"]

_EXPLICIT_MODEL_ID = re.compile(r"claude-[a-z]+(?:-\d+)+")


class ModelRole(BaseModel):
    """The model (and effort level) one kind of call uses."""

    model: str
    effort: Effort | None = None

    @field_validator("model")
    @classmethod
    def _explicit_id(cls, value: str) -> str:
        # Aliases like "haiku" resolve to whatever the CLI considers current: not reproducible.
        if not _EXPLICIT_MODEL_ID.fullmatch(value):
            raise ValueError(f"use an explicit model ID such as 'claude-sonnet-5-5', not {value!r}")
        return value


class BackoffSettings(BaseModel):
    """Waits after rate-limit errors.

    Transient limits (429/529, overload): waits grow exponentially from ``initial_s``, each
    capped at ``max_s``. Once the total wait would exceed ``max_total_s``, the run pauses
    cleanly so it can be resumed later.

    Subscription usage windows ("You've hit your session limit · resets 7:10pm"): when the
    message names a reset time within ``max_reset_wait_s``, the client sleeps until then (plus
    ``reset_margin_s``) and carries on, at most ``max_reset_waits`` times per request. A later
    reset (e.g. a weekly limit) pauses the run with the reset time in the error.
    """

    initial_s: float = 60.0
    max_s: float = 1800.0
    max_total_s: float = 7200.0
    wait_for_reset: bool = True
    max_reset_wait_s: float = 6 * 3600.0
    reset_margin_s: float = 120.0
    max_reset_waits: int = 2


class LLMSettings(BaseModel):
    binary: str = "claude"
    mode: Literal["live", "replay"] = "live"
    max_concurrency: int = Field(default=3, ge=1, le=8)
    timeout_s: int = 600
    cache_path: Path = Path("cache/llm_cache.sqlite")
    ledger_dir: Path = Path("runs/ledger")
    backoff: BackoffSettings = Field(default_factory=BackoffSettings)
    roles: dict[str, ModelRole] = Field(default_factory=dict)

    def role(self, name: str) -> ModelRole:
        if name not in self.roles:
            raise KeyError(f"unknown LLM role {name!r}; configured roles: {sorted(self.roles)}")
        return self.roles[name]


class RetrievalSettings(BaseModel):
    """The local retrieval models (embedders keyed by a short name) and the Qdrant store."""

    embedders: dict[str, str] = Field(
        default_factory=lambda: {
            "bge-base": "BAAI/bge-base-en-v1.5",
            "qwen3-0.6b": "Qwen/Qwen3-Embedding-0.6B",
        }
    )
    reranker: str = "BAAI/bge-reranker-v2-m3"
    sparse: str = "Qdrant/bm25"
    qdrant_url: str = "http://localhost:6333"
    # Candidates fetched per search before reranking (and per prefetch in hybrid mode).
    candidate_pool: int = Field(default=30, ge=1, le=500)
    # Encoding batch sizes and the token limit applied to every embedder and the reranker.
    batch_size: int = Field(default=32, ge=1, le=512)
    max_seq_length: int = Field(default=512, ge=32, le=8192)


class SynthSettings(BaseModel):
    """Synthetic warehouse generator (``cardpilot data synth``): size, window and anomaly rate."""

    seed: int = 20261121
    n_users: int = Field(default=500, ge=1, le=99999)
    start: date = date(2025, 10, 1)  # the window includes Diwali 2025 (20 Oct)
    months: int = Field(default=12, ge=1, le=36)
    anomaly_rate: float = Field(default=0.04, ge=0.0, le=0.5)


class SQLSettings(BaseModel):
    """Text-to-SQL over the warehouse (``cardpilot.retrieval.sql``)."""

    warehouse_path: Path = Path("data/processed/warehouse.duckdb")  # never labels.duckdb
    row_cap: int = Field(default=200, ge=1, le=10000)  # LIMIT injected or lowered to this
    timeout_s: float = Field(default=10.0, gt=0, le=600)  # per query; then interrupted
    max_retries: int = Field(default=1, ge=0, le=3)  # regenerations after an error
    as_of: date = date(2026, 11, 21)  # "today" for relative dates in questions


class KGSettings(BaseModel):
    """The Neo4j knowledge graph (``cardpilot.kg``).

    The password is not a setting: it is ``NEO4J_PASSWORD`` in the environment or in ``.env``
    (shared with docker-compose.yml), read by ``cardpilot.stores.neo4j.neo4j_password``.
    """

    uri: str = "bolt://localhost:7687"
    user: str = "neo4j"
    database: str = "neo4j"
    connection_timeout_s: float = Field(default=10.0, gt=0, le=300)
    query_timeout_s: float = Field(default=60.0, gt=0, le=3600)
    batch_size: int = Field(default=500, ge=1, le=50000)
    extraction_dir: Path = Path("data/kg")


class GraphSettings(BaseModel):
    """Graph retrieval: Cypher templates and validated Text2Cypher (experiment E3)."""

    mode: Literal["templates", "text2cypher", "both"] = "both"  # the E3 factor
    row_cap: int = Field(default=50, ge=1, le=1000)  # LIMIT injected or lowered; rows fetched
    timeout_s: float = Field(default=10.0, gt=0, le=600)  # per read transaction
    max_depth: int = Field(default=4, ge=1, le=10)  # upper bound for variable-length patterns
    max_retries: int = Field(default=1, ge=0, le=3)  # regenerations after an error
    max_text_chars: int = Field(default=1500, ge=100, le=100000)  # per string value in rows
    link_embedding: bool = False  # entity-linker embedding fallback (loads bge-base)
    prompt_version: int = Field(default=1, ge=1)  # graph_* / text2cypher_* prompt files
    as_of: date = date(2026, 11, 21)  # "today" for questions without a date


class ArmVectorSettings(BaseModel):
    """A vector-retrieval configuration for an arm (mirrors
    ``cardpilot.retrieval.vector.VectorConfig``, which is not imported here to keep this module
    free of retrieval dependencies)."""

    strategy: Literal["structural", "fixed"] = "structural"
    embedder: str = "bge-base"
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    rerank: bool = True
    k: int = Field(default=5, ge=1, le=200)
    candidate_pool: int = Field(default=30, ge=1, le=500)


class SynthesisArmSettings(BaseModel):
    """The answer-synthesis step every arm shares (``cardpilot.agent.synthesis``)."""

    prompt_version: int = Field(default=2, ge=1)  # synthesis_system.vN + synthesis.vN


class A1Settings(BaseModel):
    """A1, vector-only RAG."""

    vector: ArmVectorSettings = Field(default_factory=ArmVectorSettings)


class A3Settings(BaseModel):
    """A3, SQL-only (text-to-SQL for the asking user, then synthesis)."""

    max_rows: int = Field(default=50, ge=1, le=1000)  # result rows shown to synthesis
    abstain_on_empty: bool = False  # True: a query matching no rows abstains without synthesis


class A2Settings(BaseModel):
    """A2, graph-only (``cardpilot.retrieval.graph`` for the question, then synthesis)."""

    mode: Literal["templates", "text2cypher", "both"] | None = None  # None: ``graph.mode``
    max_rows: int = Field(default=30, ge=1, le=1000)  # result rows shown to synthesis
    abstain_on_empty: bool = False  # True: a query matching nothing abstains without synthesis


class A4Settings(BaseModel):
    """A4, all stores without routing (vector as ``a1.vector``, graph as A2, SQL as A3)."""

    evidence_cap: int = Field(default=20, ge=1, le=1000)  # passages / rows per store


class RoutedSettings(BaseModel):
    """The routed workflow, arms A5-A8 (``cardpilot.agent.workflow``, ``cardpilot.router``)."""

    evidence_cap: int = Field(default=20, ge=1, le=1000)  # passages / rows per store
    retry: bool = True  # the grade step's single retry round
    # With reranking, a vector result whose best reranker score is below this is "weak" (it
    # still reaches synthesis, but triggers the retry). Uncalibrated: null turns it off.
    weak_vector_score: float | None = Field(default=0.01, ge=0, le=1)
    router_prompt_version: int = Field(default=1, ge=1)  # router_system.vN + router.vN (A5)
    learned_model: Path = Path("data/processed/router/learned-bge-base.joblib")  # A6
    learned_threshold: float | None = Field(default=None, gt=0, lt=1)  # None: the saved one
    oracle_golden: Path = Path("evals/golden/v1/questions.jsonl")  # A8 (the frozen set)
    checkpoint_path: Path = Path("runs/checkpoints/chat.sqlite")  # demo chat memory only


class A9Settings(BaseModel):
    """A9, the ReAct agent (``cardpilot.agent.react``): tools are the stores as in A5-A8."""

    max_steps: int = Field(default=6, ge=2, le=12)  # decide steps; the last is a forced finish
    evidence_cap: int = Field(default=20, ge=1, le=1000)  # passages / rows per tool call
    prompt_version: int = Field(default=1, ge=1)  # react_system.vN + react_decide.vN
    block_chars: int = Field(default=1500, ge=100)  # observation shown per block (decide prompt)
    step_chars: int = Field(default=6000, ge=200)  # observation shown per tool call
    observation_chars: int = Field(default=20000, ge=500)  # all observations; oldest compacted


class ArmsSettings(BaseModel):
    """Experiment arms (``cardpilot.agent.pipelines``)."""

    synthesis: SynthesisArmSettings = Field(default_factory=SynthesisArmSettings)
    a1: A1Settings = Field(default_factory=A1Settings)
    a2: A2Settings = Field(default_factory=A2Settings)
    a3: A3Settings = Field(default_factory=A3Settings)
    a4: A4Settings = Field(default_factory=A4Settings)
    routed: RoutedSettings = Field(default_factory=RoutedSettings)
    a9: A9Settings = Field(default_factory=A9Settings)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CARDPILOT_",
        env_nested_delimiter="__",
        env_file=REPO_ROOT / ".env",  # CARDPILOT_* only; other keys (NEO4J_PASSWORD) are ignored
        env_file_encoding="utf-8",
        yaml_file=DEFAULT_CONFIG,
        extra="ignore",
    )

    llm: LLMSettings = Field(default_factory=LLMSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    synth: SynthSettings = Field(default_factory=SynthSettings)
    sql: SQLSettings = Field(default_factory=SQLSettings)
    kg: KGSettings = Field(default_factory=KGSettings)
    graph: GraphSettings = Field(default_factory=GraphSettings)
    arms: ArmsSettings = Field(default_factory=ArmsSettings)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Precedence: explicit arguments > environment > .env file > YAML defaults.
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls),
        )


def resolve_path(path: Path) -> Path:
    """Read relative paths from the repository root, so commands work from any directory."""
    return path if path.is_absolute() else REPO_ROOT / path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
