"""Neo4j connection, schema-as-code and small read/write helpers for the knowledge graph.

The password is ``NEO4J_PASSWORD`` (shared with docker-compose.yml), read from the environment
or the repository's ``.env``. It is never logged, printed or written anywhere.

Every label has exactly one key property (``KEY_PROPERTY``) with a uniqueness constraint, so a
node's evidence id is ``kg:<label>:<key>`` (e.g. ``kg:Clause:rbi-cc-dc-directions-2025#23(5)``).
"""

from __future__ import annotations

import logging
import os
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

from dotenv import dotenv_values
from neo4j import Driver, GraphDatabase, NotificationMinimumSeverity, Query, RoutingControl

from cardpilot.config import REPO_ROOT, KGSettings, get_settings

log = logging.getLogger(__name__)

PASSWORD_ENV = "NEO4J_PASSWORD"

# label -> its unique key property. Evidence ids are kg:<label>:<value of this property>.
KEY_PROPERTY: dict[str, str] = {
    "Regulation": "id",
    "Clause": "key",
    "Topic": "name",
    "Issuer": "issuer_id",
    "Card": "card_id",
    "Network": "name",
    "Category": "name",
    "Merchant": "merchant_id",
    "RewardRule": "fact_id",
    "Fee": "fact_id",
    "Benefit": "fact_id",
    "Term": "fact_id",
}

# Secondary (non-unique) indexes used by the Cypher templates and the linker.
INDEXES: tuple[tuple[str, str], ...] = (
    ("Clause", "source_id"),
    ("Clause", "para"),
    ("Clause", "effective_from"),
    ("Fee", "kind"),
    ("Benefit", "kind"),
    ("Term", "kind"),
    ("Merchant", "brand"),
    ("Card", "name"),
)


def evidence_id(label: str, key: str) -> str:
    """The citation id of a graph node, e.g. ``kg:Card:hdfc-millennia``."""
    if label not in KEY_PROPERTY:
        raise KeyError(f"unknown label {label!r}")
    return f"kg:{label}:{key}"


def neo4j_password() -> str:
    """NEO4J_PASSWORD from the environment, else from the repository's .env file."""
    value = os.environ.get(PASSWORD_ENV) or dotenv_values(REPO_ROOT / ".env").get(PASSWORD_ENV)
    if not value:
        raise RuntimeError(f"{PASSWORD_ENV} is not set (environment or {REPO_ROOT / '.env'})")
    return value


def get_driver(settings: KGSettings | None = None) -> Driver:
    settings = settings or get_settings().kg
    driver = GraphDatabase.driver(
        settings.uri,
        auth=(settings.user, neo4j_password()),
        connection_timeout=settings.connection_timeout_s,
        # Planner hints ("cartesian product" etc.) arrive as INFO notifications; keep warnings.
        notifications_min_severity=NotificationMinimumSeverity.WARNING,
    )
    return driver


@contextmanager
def driver_session(settings: KGSettings | None = None) -> Iterator[Driver]:
    driver = get_driver(settings)
    try:
        driver.verify_connectivity()
        yield driver
    finally:
        driver.close()


def _query(text: str, timeout_s: float | None) -> Query:
    # Our Cypher is built from constants in code, never from user input (Text2Cypher validates
    # its own queries before they reach this layer).
    return Query(text, timeout=timeout_s)


def run_write(
    driver: Driver,
    cypher: str,
    params: Mapping[str, Any] | None = None,
    *,
    settings: KGSettings | None = None,
) -> None:
    settings = settings or get_settings().kg
    driver.execute_query(
        _query(cypher, settings.query_timeout_s),
        parameters_=dict(params or {}),
        database_=settings.database,
        routing_=RoutingControl.WRITE,
    )


def run_autocommit(
    driver: Driver,
    cypher: str,
    params: Mapping[str, Any] | None = None,
    *,
    settings: KGSettings | None = None,
) -> None:
    """An auto-commit query: needed for ``CALL { ... } IN TRANSACTIONS`` (batched deletes)."""
    settings = settings or get_settings().kg
    with driver.session(database=settings.database) as session:
        session.run(_query(cypher, settings.query_timeout_s), dict(params or {})).consume()


def run_read(
    driver: Driver,
    cypher: str,
    params: Mapping[str, Any] | None = None,
    *,
    settings: KGSettings | None = None,
    timeout_s: float | None = None,
) -> list[dict[str, Any]]:
    settings = settings or get_settings().kg
    records, _, _ = driver.execute_query(
        _query(cypher, timeout_s or settings.query_timeout_s),
        parameters_=dict(params or {}),
        database_=settings.database,
        routing_=RoutingControl.READ,
    )
    return [record.data() for record in records]


def batched(rows: Sequence[Mapping[str, Any]], size: int) -> Iterable[list[Mapping[str, Any]]]:
    for start in range(0, len(rows), size):
        yield list(rows[start : start + size])


def write_rows(
    driver: Driver,
    cypher: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    settings: KGSettings | None = None,
) -> int:
    """Run ``cypher`` (which must ``UNWIND $rows AS row``) over ``rows`` in batches."""
    settings = settings or get_settings().kg
    for batch in batched(rows, settings.batch_size):
        run_write(driver, cypher, {"rows": batch}, settings=settings)
    return len(rows)


def schema_statements() -> list[str]:
    """Idempotent constraints (one unique key per label) and secondary indexes."""
    statements = [
        f"CREATE CONSTRAINT {label.lower()}_{prop}_unique IF NOT EXISTS "
        f"FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE"
        for label, prop in KEY_PROPERTY.items()
    ]
    statements += [
        f"CREATE INDEX {label.lower()}_{prop}_idx IF NOT EXISTS FOR (n:{label}) ON (n.{prop})"
        for label, prop in INDEXES
    ]
    return statements


def apply_schema(driver: Driver, settings: KGSettings | None = None) -> None:
    for statement in schema_statements():
        run_write(driver, statement, settings=settings)


def graph_counts(
    driver: Driver, settings: KGSettings | None = None
) -> tuple[Counter[str], Counter[str]]:
    """(nodes per label, relationships per type)."""
    nodes: Counter[str] = Counter()
    for row in run_read(
        driver,
        "MATCH (n) UNWIND labels(n) AS label RETURN label, count(*) AS n",
        settings=settings,
    ):
        nodes[row["label"]] = row["n"]
    rels: Counter[str] = Counter()
    for row in run_read(
        driver, "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS n", settings=settings
    ):
        rels[row["type"]] = row["n"]
    return nodes, rels
