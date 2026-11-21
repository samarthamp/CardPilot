"""Local encoders for the vector store: dense embedders, the BM25 sparse encoder and a reranker.

* Dense embedders (``sentence-transformers``) are picked by their short name in
  ``settings.retrieval.embedders`` and loaded at the revision pinned in
  ``data/manifests/models.lock.json``, on the GPU in fp16 when there is one.
* Each embedder has explicit query and document prompts (:data:`PROMPTS`). Asymmetric models
  want an instruction on the query side only; leaving it out silently costs recall.
* BM25 sparse vectors come from fastembed's ``Qdrant/bm25`` (term frequencies only; Qdrant adds
  the IDF part through the collection's ``Modifier.IDF``).
* :class:`EmbeddingCache` stores document embeddings on disk, keyed by model, revision, prompt,
  token limit and the sha256 of the chunk set, so rebuilding an index does not re-encode.

Models load lazily, once per process (each takes 30-45 s): use :func:`get_embedder`,
:func:`get_sparse_encoder` and :func:`get_reranker`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from cardpilot.config import RetrievalSettings, get_settings
from cardpilot.paths import PROCESSED_DIR
from cardpilot.retrieval.models import FASTEMBED_CACHE, load_lock

log = logging.getLogger(__name__)

EMBEDDINGS_DIR = PROCESSED_DIR / "embeddings"

Matrix = npt.NDArray[np.float32]


@dataclass(frozen=True)
class ModelPrompts:
    """Text prepended to queries and to documents before encoding."""

    query: str
    document: str = ""


# Per-model prompts, written out rather than taken from each model's config so that they are
# visible, versioned and part of the cache key. Sources: the BGE v1.5 model card ("for short
# query to long passage retrieval, add the instruction to the query"), and Qwen3-Embedding's
# config_sentence_transformers.json ("query" prompt; documents get none).
PROMPTS: dict[str, ModelPrompts] = {
    "BAAI/bge-base-en-v1.5": ModelPrompts(
        query="Represent this sentence for searching relevant passages: "
    ),
    "Qwen/Qwen3-Embedding-0.6B": ModelPrompts(
        query=(
            "Instruct: Given a web search query, retrieve relevant passages that answer the "
            "query\nQuery:"
        )
    ),
}


class DenseEncoder(Protocol):
    """What the index builder and the retriever need from a dense embedder."""

    name: str
    model_id: str
    revision: str

    def cache_fields(self) -> dict[str, Any]: ...

    def encode_documents(self, texts: Sequence[str]) -> Matrix: ...

    def encode_queries(self, texts: Sequence[str]) -> Matrix: ...


@dataclass(frozen=True)
class SparseVec:
    indices: list[int]
    values: list[float]


class SparseEncoder(Protocol):
    def encode_documents(self, texts: Sequence[str]) -> list[SparseVec]: ...

    def encode_query(self, text: str) -> SparseVec: ...


class Scorer(Protocol):
    """A cross-encoder: one relevance score per (query, text) pair; higher is better."""

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


# --- Model loading ------------------------------------------------------------------------------


def pinned_revision(repo_id: str) -> str:
    """The commit hash `make models` recorded for this repo."""
    entry = load_lock().get(repo_id)
    if entry is None:
        raise RuntimeError(f"{repo_id} is not in models.lock.json; run `make models` first")
    return entry["revision"]


def torch_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _model_kwargs(device: str) -> dict[str, Any]:
    import torch

    return {"dtype": torch.float16} if device == "cuda" else {}


def vram_peak_mib() -> float | None:
    """Peak GPU memory allocated by PyTorch in this process (None without a GPU)."""
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated() / 2**20


def _not_downloaded(repo_id: str, error: Exception) -> RuntimeError:
    return RuntimeError(
        f"could not load {repo_id} from the local cache ({error}); run `make models`"
    )


class Embedder:
    """A sentence-transformers dense embedder; L2-normalised float32 output."""

    def __init__(
        self,
        name: str,
        model_id: str,
        revision: str,
        *,
        max_seq_length: int = 512,
        batch_size: int = 32,
    ) -> None:
        if model_id not in PROMPTS:
            raise KeyError(f"no query/document prompts defined for {model_id}; add it to PROMPTS")
        self.name = name
        self.model_id = model_id
        self.revision = revision
        self.prompts = PROMPTS[model_id]
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self._model: Any = None

    @property
    def model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            device = torch_device()
            start = time.perf_counter()
            try:
                model = SentenceTransformer(
                    self.model_id,
                    revision=self.revision,
                    device=device,
                    local_files_only=True,
                    model_kwargs=_model_kwargs(device),
                )
            except OSError as error:
                raise _not_downloaded(self.model_id, error) from error
            model.max_seq_length = min(self.max_seq_length, model.max_seq_length or 10**9)
            self._model = model
            log.info(
                "loaded %s@%s on %s in %.1f s",
                self.model_id,
                self.revision[:12],
                device,
                time.perf_counter() - start,
            )
        return self._model

    def cache_fields(self) -> dict[str, Any]:
        """Everything besides the texts that changes the document embeddings."""
        return {
            "model": self.model_id,
            "revision": self.revision,
            "document_prompt": self.prompts.document,
            "max_seq_length": self.max_seq_length,
        }

    def _encode(self, texts: Sequence[str], prompt: str, what: str) -> Matrix:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        model = self.model
        start = time.perf_counter()
        vectors = model.encode(
            list(texts),
            prompt=prompt or None,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        elapsed = time.perf_counter() - start
        if len(texts) > 1:
            log.info(
                "%s: encoded %d %s in %.1f s (%.0f/s)",
                self.name,
                len(texts),
                what,
                elapsed,
                len(texts) / max(elapsed, 1e-9),
            )
        return np.asarray(vectors, dtype=np.float32)

    def encode_documents(self, texts: Sequence[str]) -> Matrix:
        return self._encode(texts, self.prompts.document, "documents")

    def encode_queries(self, texts: Sequence[str]) -> Matrix:
        return self._encode(texts, self.prompts.query, "queries")


class Bm25Encoder:
    """fastembed ``Qdrant/bm25`` (ONNX-free, CPU), loaded from the pinned Hugging Face snapshot."""

    def __init__(self, model_id: str, revision: str) -> None:
        self.model_id = model_id
        self.revision = revision
        self._model: Any = None

    @property
    def model(self) -> Any:
        if self._model is None:
            from fastembed import SparseTextEmbedding
            from huggingface_hub import snapshot_download

            try:
                path = snapshot_download(
                    self.model_id, revision=self.revision, local_files_only=True
                )
                self._model = SparseTextEmbedding(self.model_id, specific_model_path=path)
            except Exception:  # not in the HF cache: let fastembed fetch it into its own cache
                log.warning(
                    "%s not in the Hugging Face cache; fastembed will fetch it", self.model_id
                )
                self._model = SparseTextEmbedding(self.model_id, cache_dir=str(FASTEMBED_CACHE))
        return self._model

    @staticmethod
    def _convert(embedding: Any) -> SparseVec:
        return SparseVec(
            indices=[int(i) for i in embedding.indices],
            values=[float(v) for v in embedding.values],
        )

    def encode_documents(self, texts: Sequence[str]) -> list[SparseVec]:
        start = time.perf_counter()
        vectors = [self._convert(e) for e in self.model.embed(list(texts))]
        elapsed = time.perf_counter() - start
        log.info(
            "bm25: encoded %d documents in %.1f s (%.0f/s)",
            len(texts),
            elapsed,
            len(texts) / max(elapsed, 1e-9),
        )
        return vectors

    def encode_query(self, text: str) -> SparseVec:
        return self._convert(next(iter(self.model.query_embed(text))))


class Reranker:
    """A sentence-transformers CrossEncoder (``bge-reranker-v2-m3``) in fp16 on the GPU."""

    def __init__(
        self, model_id: str, revision: str, *, max_length: int = 512, batch_size: int = 32
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.max_length = max_length
        self.batch_size = batch_size
        self._model: Any = None

    @property
    def model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            device = torch_device()
            start = time.perf_counter()
            try:
                self._model = CrossEncoder(
                    self.model_id,
                    revision=self.revision,
                    device=device,
                    local_files_only=True,
                    max_length=self.max_length,
                    model_kwargs=_model_kwargs(device),
                )
            except OSError as error:
                raise _not_downloaded(self.model_id, error) from error
            log.info(
                "loaded %s@%s on %s in %.1f s",
                self.model_id,
                self.revision[:12],
                device,
                time.perf_counter() - start,
            )
        return self._model

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        scores = self.model.predict(
            [(query, text) for text in texts],
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [float(s) for s in np.asarray(scores, dtype=np.float32).ravel()]


@cache
def get_embedder(name: str) -> Embedder:
    """The dense embedder with this short name (e.g. ``bge-base``); one instance per process."""
    settings = get_settings().retrieval
    if name not in settings.embedders:
        raise KeyError(f"unknown embedder {name!r}; configured: {sorted(settings.embedders)}")
    model_id = settings.embedders[name]
    return Embedder(
        name,
        model_id,
        pinned_revision(model_id),
        max_seq_length=settings.max_seq_length,
        batch_size=settings.batch_size,
    )


@lru_cache(maxsize=1)
def get_sparse_encoder() -> Bm25Encoder:
    model_id = get_settings().retrieval.sparse
    return Bm25Encoder(model_id, pinned_revision(model_id))


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    settings: RetrievalSettings = get_settings().retrieval
    return Reranker(
        settings.reranker,
        pinned_revision(settings.reranker),
        max_length=settings.max_seq_length,
        batch_size=settings.batch_size,
    )


# --- Embedding cache -----------------------------------------------------------------------------


def chunk_set_sha256(ids: Sequence[str], texts: Sequence[str]) -> str:
    """A hash of the ordered (chunk id, text) pairs: any edit, addition or reorder changes it."""
    if len(ids) != len(texts):
        raise ValueError("ids and texts differ in length")
    digest = hashlib.sha256()
    for chunk_id, text in zip(ids, texts, strict=True):
        digest.update(json.dumps([chunk_id, text], ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def cache_key(fields: dict[str, Any], chunk_set: str) -> str:
    payload = json.dumps({**fields, "chunk_set": chunk_set}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _slug(model_id: str) -> str:
    return re.sub(r"[^a-z0-9.-]+", "-", model_id.lower()).strip("-")


class EmbeddingCache:
    """Document embeddings as ``<model>__<key16>.npy`` with a JSON sidecar describing the key."""

    def __init__(self, directory: Path = EMBEDDINGS_DIR) -> None:
        self.directory = directory

    def path(self, model_id: str, key: str) -> Path:
        return self.directory / f"{_slug(model_id)}__{key[:16]}.npy"

    def get(self, model_id: str, key: str, rows: int) -> Matrix | None:
        path = self.path(model_id, key)
        if not path.exists():
            return None
        matrix = np.load(path)
        if matrix.shape[0] != rows:  # a truncated or foreign file: ignore it, it gets rewritten
            log.warning("ignoring %s: %d rows, expected %d", path.name, matrix.shape[0], rows)
            return None
        return np.asarray(matrix, dtype=np.float32)

    def put(self, model_id: str, key: str, matrix: Matrix, meta: dict[str, Any]) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.path(model_id, key)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, matrix)
        tmp.replace(path)
        sidecar = {**meta, "key": key, "shape": list(matrix.shape)}
        path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
        return path


def encode_documents_cached(
    embedder: DenseEncoder,
    ids: Sequence[str],
    texts: Sequence[str],
    cache: EmbeddingCache | None = None,
) -> tuple[Matrix, bool]:
    """Document embeddings for these chunks, from the cache when possible. Returns (matrix, hit)."""
    cache = cache or EmbeddingCache()
    chunk_set = chunk_set_sha256(ids, texts)
    fields = embedder.cache_fields()
    key = cache_key(fields, chunk_set)
    cached = cache.get(embedder.model_id, key, len(ids))
    if cached is not None:
        log.info("%s: %d embeddings from cache (%s)", embedder.name, len(ids), key[:16])
        return cached, True
    matrix = embedder.encode_documents(texts)
    cache.put(embedder.model_id, key, matrix, {**fields, "chunk_set": chunk_set, "rows": len(ids)})
    return matrix, False
