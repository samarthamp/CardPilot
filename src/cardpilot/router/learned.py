"""A6 learned router: query embeddings + one-vs-rest logistic regression, multi-label.

Each question is embedded with the bge-base query encoder (``cardpilot.retrieval.embed``, the
same model the vector store uses, so no extra model is loaded) and four independent binary
classifiers score it: one per store (``vector``, ``graph``, ``sql``) and one for ``none``
(the golden set's T6 items have no gold store: out of scope).

Decision rule, with threshold ``t`` (default 0.5):

* the stores scoring at least ``t``, most likely first;
* none of them, but ``none`` at least ``t``: out of scope (abstain without retrieval);
* none of them and ``none`` below ``t``: the single most likely store.

``sql`` is never chosen without a cardholder (the next most likely store replaces it).
Training data is the router-train split, disjoint from the golden set; until it
exists the router can be built and unit-tested but not trained, and the A6 arm refuses to start
without a saved model (:func:`load_router`). Models are saved with joblib together with the
labels, threshold, embedder name and training counts; :meth:`LearnedRouter.load` checks the
embedder matches.

Thread safety: the encoder runs under :data:`cardpilot.agent.evidence.MODEL_LOCK` (shared with the
vector retriever, which uses the same process-wide model); prediction itself is read-only.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np

from cardpilot.agent.state import STORES, Store
from cardpilot.router.base import RouteDecision, complete_ranking

NONE_LABEL: Final = "none"
LABELS: Final[tuple[str, ...]] = (*STORES, NONE_LABEL)
FORMAT_VERSION: Final = 1
DEFAULT_THRESHOLD: Final = 0.5


class QueryEncoder(Protocol):
    name: str

    def encode_queries(self, texts: Sequence[str]) -> Any: ...


class LearnedRouterNotTrainedError(RuntimeError):
    """No trained model: fit one, or train and save it first (router-train split)."""


def label_matrix(labels: Sequence[Sequence[str]]) -> np.ndarray[Any, Any]:
    """Binary matrix (n x 4) over :data:`LABELS`; an empty label set means ``none``."""
    rows = []
    for item in labels:
        stores = {s for s in item if s in STORES}
        unknown = set(item) - set(STORES) - {NONE_LABEL}
        if unknown:
            raise ValueError(f"unknown router labels {sorted(unknown)}")
        rows.append([1 if label in stores else 0 for label in STORES] + [0 if stores else 1])
    return np.asarray(rows, dtype=np.int64)


ROUTER_TRAIN_PATH: Final = Path("evals/golden/v1/router_train.jsonl")


def training_data(path: Path = ROUTER_TRAIN_PATH) -> tuple[list[str], list[list[str]]]:
    """Questions and router labels from a ``GoldenItem`` JSONL file (the router-train split):
    the label of an item is its ``gold.stores``; an empty list means ``none``.
    A relative ``path`` is resolved against the repository root."""
    from cardpilot.config import resolve_path
    from cardpilot.evaluation.schema import load_golden

    items = load_golden(resolve_path(path))
    questions = [i.question for i in items]
    labels: list[list[str]] = [list(i.gold.stores) for i in items]
    label_matrix(labels)  # unknown labels fail here, before any embedding
    return questions, labels


class LearnedRouter:
    name = "learned"

    def __init__(
        self,
        encoder: QueryEncoder,
        *,
        threshold: float = DEFAULT_THRESHOLD,
        c: float = 1.0,
        lock: AbstractContextManager[Any] | None = None,
    ) -> None:
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be in (0, 1)")
        self.encoder = encoder
        self.threshold = threshold
        self.c = c
        self.classifier: Any = None
        self.trained: dict[str, Any] = {}
        if lock is None:
            from cardpilot.agent.evidence import MODEL_LOCK

            lock = MODEL_LOCK
        self._lock = lock

    @property
    def is_trained(self) -> bool:
        return self.classifier is not None

    def embed(self, questions: Sequence[str]) -> np.ndarray[Any, Any]:
        with self._lock:
            vectors = self.encoder.encode_queries(list(questions))
        return np.asarray(vectors, dtype=np.float32)

    def fit(self, questions: Sequence[str], labels: Sequence[Sequence[str]]) -> LearnedRouter:
        """Train on questions and their gold store lists (empty list: out of scope)."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.multiclass import OneVsRestClassifier

        if len(questions) != len(labels):
            raise ValueError("questions and labels differ in length")
        if not questions:
            raise ValueError("no training data")
        y = label_matrix(labels)
        x = self.embed(questions)
        classifier = OneVsRestClassifier(
            LogisticRegression(C=self.c, max_iter=2000, class_weight="balanced")
        )
        classifier.fit(x, y)
        self.classifier = classifier
        counts = Counter(LABELS[j] for row in y for j, v in enumerate(row) if v)
        self.trained = {
            "n": len(questions),
            "label_counts": {label: counts.get(label, 0) for label in LABELS},
            "c": self.c,
        }
        return self

    def predict_proba(self, questions: Sequence[str]) -> np.ndarray[Any, Any]:
        """Probabilities (n x 4) over :data:`LABELS`."""
        if self.classifier is None:
            raise LearnedRouterNotTrainedError("the learned router has not been trained")
        return np.asarray(self.classifier.predict_proba(self.embed(questions)), dtype=np.float64)

    def decide(self, probs: Sequence[float], *, user_id: str | None) -> RouteDecision:
        scores: dict[Store, float] = {s: round(float(probs[i]), 4) for i, s in enumerate(STORES)}
        p_none = float(probs[len(STORES)])
        ranking = sorted(STORES, key=lambda s: (-scores[s], STORES.index(s)))
        allowed = [s for s in ranking if user_id is not None or s != "sql"]
        chosen = [s for s in allowed if scores[s] >= self.threshold]
        summary = ", ".join(f"{s} {scores[s]:.2f}" for s in ranking) + f", none {p_none:.2f}"
        if not chosen and p_none >= self.threshold:
            return RouteDecision(
                out_of_scope=True, rationale=f"none ≥ {self.threshold}: {summary}", scores=scores
            )
        if not chosen:
            chosen = allowed[:1]
        return RouteDecision(
            stores=chosen,
            rationale=f"threshold {self.threshold}: {summary}",
            ranking=complete_ranking([*allowed, *ranking]),
            scores=scores,
        )

    def predict(
        self, questions: Sequence[str], *, user_ids: Sequence[str | None] | None = None
    ) -> list[RouteDecision]:
        users = list(user_ids) if user_ids is not None else [None] * len(questions)
        probs = self.predict_proba(questions)
        return [self.decide(row, user_id=user) for row, user in zip(probs, users, strict=True)]

    def route(self, question: str, *, user_id: str | None = None) -> RouteDecision:
        return self.predict([question], user_ids=[user_id])[0]

    # -- persistence ------------------------------------------------------------------------

    def save(self, path: Path) -> Path:
        import joblib  # type: ignore[import-untyped]

        if self.classifier is None:
            raise LearnedRouterNotTrainedError("nothing to save: the router has not been trained")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "format": FORMAT_VERSION,
                "labels": list(LABELS),
                "threshold": self.threshold,
                "embedder": getattr(self.encoder, "name", None),
                "trained": self.trained,
                "classifier": self.classifier,
            },
            path,
        )
        return path

    @classmethod
    def load(
        cls,
        path: Path,
        encoder: QueryEncoder,
        *,
        threshold: float | None = None,
        lock: AbstractContextManager[Any] | None = None,
    ) -> LearnedRouter:
        import joblib

        if not path.exists():
            raise LearnedRouterNotTrainedError(
                f"no trained learned-router model at {path}. Train it on the router-train split "
                "(LearnedRouter.fit(...).save(path), or `make router`) before running arm A6."
            )
        payload = joblib.load(path)
        if not isinstance(payload, dict) or payload.get("format") != FORMAT_VERSION:
            raise ValueError(f"{path} is not a learned-router model (format {FORMAT_VERSION})")
        if list(payload.get("labels", [])) != list(LABELS):
            raise ValueError(f"{path}: labels {payload.get('labels')} != {list(LABELS)}")
        name = getattr(encoder, "name", None)
        if payload.get("embedder") != name:
            raise ValueError(
                f"{path} was trained with embedder {payload.get('embedder')!r}, not {name!r}"
            )
        router = cls(
            encoder,
            threshold=threshold if threshold is not None else float(payload["threshold"]),
            lock=lock,
        )
        router.classifier = payload["classifier"]
        router.trained = dict(payload.get("trained") or {})
        return router


__all__ = [
    "DEFAULT_THRESHOLD",
    "LABELS",
    "NONE_LABEL",
    "ROUTER_TRAIN_PATH",
    "LearnedRouter",
    "LearnedRouterNotTrainedError",
    "QueryEncoder",
    "label_matrix",
    "training_data",
]
