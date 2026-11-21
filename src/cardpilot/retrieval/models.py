"""Download the local retrieval models and pin their exact revisions.

Embedders and the reranker come from the Hugging Face Hub (cached in ``~/.cache/huggingface``).
The lock file records each model's commit hash, so later loads can pass ``revision=`` and a
rebuilt index uses exactly the same weights.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from cardpilot.config import RetrievalSettings
from cardpilot.paths import MANIFEST_DIR

MODELS_LOCK = MANIFEST_DIR / "models.lock.json"
FASTEMBED_CACHE = Path.home() / ".cache" / "fastembed"

# Weights in formats we never load (we use safetensors through PyTorch).
_SKIP = [
    "*.onnx",
    "onnx/*",
    "openvino/*",
    "*.h5",
    "*.msgpack",
    "*.ot",
    "pytorch_model.bin",
    "tf_model.h5",
    "flax_model.msgpack",
    "rust_model.ot",
]


def hub_models(settings: RetrievalSettings) -> list[str]:
    """Every Hub repo the retrieval stack needs (dense embedders, reranker, sparse model)."""
    return [*settings.embedders.values(), settings.reranker, settings.sparse]


def download(repo_id: str) -> str:
    """Fetch one repo into the Hugging Face cache; return the commit hash it resolved to."""
    from huggingface_hub import snapshot_download  # imported lazily: only this command needs it

    path = snapshot_download(repo_id, ignore_patterns=_SKIP)
    return Path(path).name  # .../snapshots/<commit hash>


def load_lock(path: Path = MODELS_LOCK) -> dict[str, dict[str, str]]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_lock(entries: dict[str, dict[str, str]], path: Path = MODELS_LOCK) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {key: entries[key] for key in sorted(entries)}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def download_all(settings: RetrievalSettings) -> dict[str, dict[str, str]]:
    """Download every model and update the lock with the revisions actually fetched."""
    lock = load_lock()
    for repo_id in hub_models(settings):
        revision = download(repo_id)
        lock[repo_id] = {"revision": revision, "fetched_at": datetime.now(UTC).isoformat()}
    save_lock(lock)
    return lock
