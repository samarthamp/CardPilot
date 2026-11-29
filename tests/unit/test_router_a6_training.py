"""A6 training and calibration (cardpilot.router.train) on a fake, separable encoder."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence

import numpy as np

from cardpilot.router.learned import LearnedRouter
from cardpilot.router.train import calibrate, exact_accuracy

# one direction per label combination, plus noise
_DIRECTIONS = {"vector": 0, "graph": 1, "sql": 2, "none": 3}


class FakeEncoder:
    name = "fake"

    def encode_queries(self, questions: Sequence[str]) -> list[list[float]]:
        rng = np.random.default_rng(len(questions))
        out = []
        for q in questions:
            v = rng.normal(0, 0.05, 8)
            for word, k in _DIRECTIONS.items():
                if word in q:
                    v[k] += 1.0
            out.append(v.tolist())
        return out


def _data(n: int = 120) -> tuple[list[str], list[list[str]], list[str | None], list[str]]:
    kinds = [
        (["vector"], "vector"),
        (["graph"], "graph"),
        (["sql"], "sql"),
        ([], "none"),
        (["graph", "vector"], "graph vector"),
    ]
    questions, labels, users, groups = [], [], [], []
    for i in range(n):
        stores, words = kinds[i % len(kinds)]
        questions.append(f"q{i} about {words}")
        labels.append(stores)
        users.append("u0001" if "sql" in stores else None)
        groups.append(f"g{i % 7}")  # coprime with the 5 kinds: every group mixes kinds
    return questions, labels, users, groups


def test_calibration_finds_the_separable_signal() -> None:
    questions, labels, users, groups = _data()
    encoder = FakeEncoder()
    router = LearnedRouter(encoder, lock=contextlib.nullcontext())
    x = router.embed(questions)
    report = calibrate(
        x, labels, users, groups, encoder, folds=5, c_grid=(1.0,), thresholds=(0.3, 0.5, 0.7)
    )
    assert report["best"]["accuracy"] >= 0.9
    assert set(report["grid"]) == {"C=1.0 t=0.3", "C=1.0 t=0.5", "C=1.0 t=0.7"}


def test_sql_is_never_chosen_without_a_cardholder() -> None:
    router = LearnedRouter(FakeEncoder(), threshold=0.5, lock=contextlib.nullcontext())
    probs = np.array([[0.1, 0.2, 0.9, 0.1]])  # vector, graph, sql, none
    assert exact_accuracy(router, probs, [["sql"]], ["u0001"]) == 1.0
    # without a user the router falls back to the most likely allowed store
    assert exact_accuracy(router, probs, [["sql"]], [None]) == 0.0
