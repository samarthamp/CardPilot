"""Deterministic fake arms for the runner and summarizer tests (no LLM, no stores).

Importable as ``fixtures.fake_arms`` (pytest puts ``tests/`` on ``sys.path``), so experiment
configs can name ``fixtures.fake_arms:make_echo`` as a dotted factory path.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from cardpilot.agent.pipeline import PipelineResult
from cardpilot.agent.state import Answer
from cardpilot.evaluation.schema import GoldenItem, Latency, Tokens, load_golden

FIXTURES = Path(__file__).resolve().parent
GOLDEN_SMOKE = FIXTURES / "golden_smoke.jsonl"
GOLDEN_SMOKE_SHA256 = "b83658e0abb3dc6740bd60c703f7f7956d13e5396b56f572581ae1f356c07c57"

# What a fake arm does for one qid: an Answer, an exception to raise, or a callable producing one.
Behaviour = Answer | BaseException | Callable[[], Answer]


def golden_items() -> list[GoldenItem]:
    return load_golden(GOLDEN_SMOKE)


def gold_answer(item: GoldenItem) -> Answer:
    """The answer a perfect arm gives."""
    if item.gold.abstain:
        return Answer.abstain("I cannot answer that from the evidence.")
    return Answer(answer=item.gold.answer, value=item.gold.value)


class FakePipeline:
    """Answers by qid (looked up from the question text), records calls, tracks concurrency."""

    def __init__(
        self,
        arm: str = "FAKE",
        behaviours: Mapping[str, Behaviour] | None = None,
        *,
        delay: float | Mapping[str, float] = 0.0,
        notional_usd: float = 0.01,
        items: list[GoldenItem] | None = None,
    ) -> None:
        self.arm = arm
        self.items = items if items is not None else golden_items()
        self.by_question = {i.question: i for i in self.items}
        self.behaviours = dict(behaviours or {})
        self.delay = delay
        self.notional_usd = notional_usd
        self.calls: list[str] = []
        self.user_ids: dict[str, str | None] = {}
        self.cli_version = "9.9.9-fake"
        self._lock = threading.Lock()
        self._active = 0
        self.max_active = 0

    def run(self, question: str, *, user_id: str | None = None) -> PipelineResult:
        item = self.by_question[question]
        with self._lock:
            self.calls.append(item.qid)
            self.user_ids[item.qid] = user_id
            self._active += 1
            self.max_active = max(self.max_active, self._active)
        try:
            delay = (
                self.delay if isinstance(self.delay, float | int) else self.delay.get(item.qid, 0.0)
            )
            if delay:
                time.sleep(delay)
            behaviour = self.behaviours.get(item.qid, gold_answer(item))
            if isinstance(behaviour, BaseException):
                raise behaviour
            answer = behaviour if isinstance(behaviour, Answer) else behaviour()
            return PipelineResult(
                answer=answer,
                evidence_ids=list(item.gold.evidence_ids),
                llm_calls=1,
                tokens=Tokens(in_=100, out=10),
                notional_usd=self.notional_usd,
                latency_ms=Latency(retrieval=1.0, llm=10.0, total=12.0),
            )
        finally:
            with self._lock:
                self._active -= 1


def make_echo(**overrides: Any) -> FakePipeline:
    """Dotted-path factory: a perfect arm (``overrides`` go to :class:`FakePipeline`)."""
    return FakePipeline(**overrides)


def make_not_a_pipeline(**_: Any) -> object:
    return object()


NOT_CALLABLE = 42
