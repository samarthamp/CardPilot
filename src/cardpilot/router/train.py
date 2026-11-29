"""Train and calibrate A6, the learned router, on the router-train split.

``make router`` (or ``python -m cardpilot.router.train``):

1. Embed the router-train questions (``evals/golden/v1/router_train.jsonl``) once with the
   A1 query encoder.
2. Choose the regularisation ``C`` and the decision threshold by **grouped** k-fold
   cross-validation *inside router-train*: folds hold out whole templates (or source chunks), so
   the score is for question phrasings the classifier did not train on. Score = exact match of
   the chosen store set with the gold stores (``none`` = out of scope), using the router's own
   decision rule (:meth:`LearnedRouter.decide`, ``sql`` only with a cardholder).
3. Fit on all of router-train with the chosen values and save the model where A6 loads it
   (``arms.routed.learned_model``), with the threshold.
4. Report cross-validation and a sanity check on the held-out dev set (``dev.jsonl``).

Golden set v1 is never read: it is the test set (E2 measures A6 on it).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cardpilot.router.learned import LABELS, LearnedRouter, QueryEncoder, label_matrix

C_GRID: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
THRESHOLD_GRID: tuple[float, ...] = tuple(round(t, 2) for t in np.arange(0.20, 0.81, 0.05))


def _chosen(router: LearnedRouter, probs: np.ndarray[Any, Any], user_id: str | None) -> set[str]:
    decision = router.decide(list(probs), user_id=user_id)
    return set() if decision.out_of_scope else set(decision.stores)


def exact_accuracy(
    router: LearnedRouter,
    probs: np.ndarray[Any, Any],
    labels: Sequence[Sequence[str]],
    users: Sequence[str | None],
) -> float:
    hits = sum(
        _chosen(router, row, user) == set(gold)
        for row, gold, user in zip(probs, labels, users, strict=True)
    )
    return hits / len(labels)


def _classifier(c: float) -> Any:
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier

    return OneVsRestClassifier(LogisticRegression(C=c, max_iter=2000, class_weight="balanced"))


def calibrate(
    x: np.ndarray[Any, Any],
    labels: Sequence[Sequence[str]],
    users: Sequence[str | None],
    groups: Sequence[str],
    encoder: QueryEncoder,
    *,
    folds: int = 5,
    c_grid: Sequence[float] = C_GRID,
    thresholds: Sequence[float] = THRESHOLD_GRID,
) -> dict[str, Any]:
    """Grouped-CV exact-match accuracy for every (C, threshold); the best pair (ties: the
    threshold closest to 0.5, then the C closest to 1)."""
    from sklearn.model_selection import GroupKFold

    y = label_matrix(labels)
    grid: dict[str, float] = {}
    best: tuple[float, float, float] | None = None
    for c in c_grid:
        oof = np.zeros((len(labels), len(LABELS)))
        for train, test in GroupKFold(n_splits=folds).split(x, y, groups):
            model = _classifier(c).fit(x[train], y[train])
            oof[test] = model.predict_proba(x[test])
        for t in thresholds:
            acc = exact_accuracy(LearnedRouter(encoder, threshold=t), oof, labels, users)
            grid[f"C={c} t={t}"] = round(acc, 4)
            key = (acc, -abs(t - 0.5), -abs(np.log(c)))
            if best is None or key > (best[0], -abs(best[2] - 0.5), -abs(np.log(best[1]))):
                best = (acc, c, t)
    assert best is not None
    return {
        "best": {"accuracy": round(best[0], 4), "c": best[1], "threshold": best[2]},
        "grid": grid,
    }


def _item_user(meta: dict[str, Any]) -> str | None:
    user = meta.get("user_id")
    return str(user) if user else None


def main() -> None:
    from cardpilot.config import REPO_ROOT, get_settings, resolve_path
    from cardpilot.evaluation.schema import load_golden
    from cardpilot.retrieval.embed import get_embedder
    from cardpilot.router.learned import ROUTER_TRAIN_PATH

    settings = get_settings()
    items = load_golden(resolve_path(ROUTER_TRAIN_PATH))
    questions = [i.question for i in items]
    labels = [list(i.gold.stores) for i in items]
    users = [_item_user(i.meta) for i in items]
    groups = [i.template_id or str(i.meta.get("chunk_id") or i.qid) for i in items]
    encoder = get_embedder(settings.arms.a1.vector.embedder)
    probe = LearnedRouter(encoder)
    x = probe.embed(questions)

    report = calibrate(x, labels, users, groups, encoder)
    best = report["best"]
    router = LearnedRouter(encoder, threshold=best["threshold"], c=best["c"])
    router.classifier = _classifier(best["c"]).fit(x, label_matrix(labels))
    counts = label_matrix(labels).sum(axis=0)
    router.trained = {
        "n": len(questions),
        "label_counts": {label: int(n) for label, n in zip(LABELS, counts, strict=True)},
        "c": best["c"],
        "cv_exact_accuracy": best["accuracy"],
        "groups": len(set(groups)),
    }
    path = router.save(resolve_path(Path(settings.arms.routed.learned_model)))

    dev = load_golden(resolve_path(Path("evals/golden/v1/dev.jsonl")))
    dev_probs = router.predict_proba([i.question for i in dev])
    dev_acc = exact_accuracy(
        router, dev_probs, [list(i.gold.stores) for i in dev], [_item_user(i.meta) for i in dev]
    )
    report.update(
        {
            "n_train": len(questions),
            "groups": len(set(groups)),
            "dev_exact_accuracy": round(dev_acc, 4),
            "model": str(path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path),
        }
    )
    out = resolve_path(Path("evals/results/router/a6_training.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(
        f"A6 trained on {len(questions)} items ({len(set(groups))} groups): C={best['c']} "
        f"threshold={best['threshold']} cv-exact={best['accuracy']:.3f} "
        f"dev-exact={dev_acc:.3f} -> {path}; report {out}"
    )


if __name__ == "__main__":
    main()
