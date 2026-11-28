"""E2-lite routing evaluation (cardpilot.evaluation.routing) with fake routers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from test_golden_review import _item

from cardpilot.evaluation.routing import evaluate, to_markdown


class Fixed:
    def __init__(self, stores: list[str], out_of_scope: bool = False) -> None:
        self.decision = SimpleNamespace(stores=stores, out_of_scope=out_of_scope)

    def route(self, question: str, *, user_id: str | None = None) -> Any:
        return self.decision


def test_routing_accuracy_overall_by_type_and_recorded() -> None:
    items = [_item("t1-0001", "T1"), _item("t6-0001", "T6")]  # gold: [vector], [] (out of scope)
    report = evaluate(
        items,
        {"always vector": Fixed(["vector"]), "always out": Fixed([], out_of_scope=True)},
        {"recorded": {"t1-0001": ["vector"], "t6-0001": []}},
    )
    assert report["always vector"]["overall"]["exact"] == 0.5
    assert report["always vector"]["by_type"] == {"T1": 1.0, "T6": 0.0}
    assert report["always out"]["by_type"] == {"T1": 0.0, "T6": 1.0}
    assert report["recorded"]["overall"]["exact"] == 1.0
    assert "| recorded | 2 | 1.000 |" in to_markdown(report, "g.jsonl")
