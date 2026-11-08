"""Content-addressed SQLite cache of CLI responses.

The key covers everything that can change an output: model, effort, system prompt, prompt, JSON
schema and CLI version. Entries are written only after a call succeeds. An interrupted or
rate-limited run therefore resumes by skipping every call it has already made, and experiment
arms that issue an identical sub-call share one response.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from cardpilot.llm.claude_cli import CLIRequest, CLIResponse

KEY_FORMAT_VERSION = 1


def cache_key(request: CLIRequest, cli_version: str) -> str:
    material = {
        "v": KEY_FORMAT_VERSION,
        "cli": cli_version,
        "model": request.model,
        "effort": request.effort,
        "system": request.system,
        "schema": request.json_schema,
        "prompt": request.prompt,
    }
    blob = json.dumps(material, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ResponseCache:
    """Thread- and process-safe (SQLite WAL) store of CLIResponse objects by cache key."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._write_lock = threading.Lock()
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                "CREATE TABLE IF NOT EXISTS responses ("
                " key TEXT PRIMARY KEY,"
                " model TEXT NOT NULL,"
                " cli_version TEXT NOT NULL,"
                " created_at REAL NOT NULL,"
                " response TEXT NOT NULL)"
            )

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            with connection:  # commits on success, rolls back on error
                yield connection
        finally:
            connection.close()

    def get(self, key: str) -> CLIResponse | None:
        with self._db() as db:
            row = db.execute("SELECT response FROM responses WHERE key = ?", (key,)).fetchone()
        return CLIResponse.from_dict(json.loads(row[0])) if row else None

    def put(self, key: str, response: CLIResponse, *, cli_version: str) -> None:
        blob = json.dumps(response.to_dict(), ensure_ascii=False)
        with self._write_lock, self._db() as db:
            db.execute(
                "INSERT OR REPLACE INTO responses VALUES (?, ?, ?, ?, ?)",
                (key, response.model, cli_version, time.time(), blob),
            )

    def recorded_cli_versions(self) -> list[str]:
        with self._db() as db:
            rows = db.execute("SELECT DISTINCT cli_version FROM responses ORDER BY 1").fetchall()
        return [row[0] for row in rows]

    def __len__(self) -> int:
        with self._db() as db:
            (count,) = db.execute("SELECT COUNT(*) FROM responses").fetchone()
        return int(count)
