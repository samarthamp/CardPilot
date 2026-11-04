"""Where data lives on disk. data/raw, data/interim and data/processed are all rebuildable."""

from __future__ import annotations

from cardpilot.config import REPO_ROOT

DATA_DIR = REPO_ROOT / "data"
MANIFEST_DIR = DATA_DIR / "manifests"
CATALOG_DIR = DATA_DIR / "catalog"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

SOURCES_MANIFEST = MANIFEST_DIR / "sources.yaml"
SOURCES_LOCK = MANIFEST_DIR / "sources.lock.json"
PARSED_DIR = INTERIM_DIR / "parsed"
CHUNKS_DIR = PROCESSED_DIR / "chunks"
