"""The router contract shared by the routed arms A5-A8.

A router reads the (PII-redacted) question and says which stores to query::

    route(question, *, user_id) -> RouteDecision{stores, sub_questions, out_of_scope, rationale}

* ``stores``: the stores to query, most likely first (a subset of ``vector``, ``graph``,
  ``sql``). Empty exactly when ``out_of_scope``.
* ``sub_questions``: optional per-store rewrites of the question (a compositional question is
  decomposed so each store sees only its part). A store without one gets the full question.
* ``ranking``: every store, most likely first. The workflow's grade step falls back to the
  first untried store in this order when nothing usable came back.
* ``out_of_scope``: the question cannot be answered from any store; the workflow abstains
  without retrieval.

Routers that call an LLM (A5) report its cost in the decision; the others report zero calls.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field, model_validator

from cardpilot.agent.state import STORES, Store
from cardpilot.evaluation.schema import Tokens


def complete_ranking(first: list[Store]) -> list[Store]:
    """``first`` (de-duplicated), then the remaining stores in the default order."""
    seen = list(dict.fromkeys(first))
    return [*seen, *(s for s in STORES if s not in seen)]


class RouteDecision(BaseModel):
    """Which stores to query for one question, and why."""

    stores: list[Store] = Field(default_factory=list)
    sub_questions: dict[Store, str] = Field(default_factory=dict)
    out_of_scope: bool = False
    rationale: str = ""
    ranking: list[Store] = Field(default_factory=list)
    scores: dict[Store, float] | None = None  # per-store confidence (learned router)
    # LLM usage of the routing step itself (A5 only).
    llm_calls: int = Field(default=0, ge=0)
    tokens: Tokens = Field(default_factory=Tokens)
    notional_usd: float = Field(default=0.0, ge=0)
    llm_ms: float = Field(default=0.0, ge=0)
    cache_hit: bool = False

    @model_validator(mode="after")
    def _consistent(self) -> RouteDecision:
        self.stores = list(dict.fromkeys(self.stores))
        if self.out_of_scope:
            self.stores = []
            self.sub_questions = {}
        elif not self.stores:
            raise ValueError("a decision that is not out of scope needs at least one store")
        self.sub_questions = {
            store: text.strip()
            for store, text in self.sub_questions.items()
            if store in self.stores and text and text.strip()
        }
        self.ranking = complete_ranking([*self.stores, *self.ranking])
        return self

    def question_for(self, store: Store, question: str) -> str:
        return self.sub_questions.get(store, question)


@runtime_checkable
class Router(Protocol):
    """Picks the stores for one question. ``name`` identifies it in traces (llm, learned, ...)."""

    name: str

    def route(self, question: str, *, user_id: str | None = None) -> RouteDecision: ...


__all__ = ["RouteDecision", "Router", "complete_ranking"]
