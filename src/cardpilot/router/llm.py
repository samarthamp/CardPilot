"""A5 LLM router: one structured-output call (role ``router``) per question.

The system prompt (``router_system.vN``) is static for a run: instructions, the three store
descriptions and the corpus inventory (covered cards from the catalog, document titles from the
source manifest), so Claude's prompt cache serves it for every question. The user prompt
(``router.vN``) holds only the date, whether a cardholder is selected and the redacted question.

The reply is ``{rationale, out_of_scope, stores, ranking, sub_questions{vector,graph,sql}}``.
Post-processing is deterministic: ``sql`` is dropped when no cardholder is selected (the next
store in the ranking replaces it if nothing is left), empty sub-questions mean "use the full
question", and an unusable reply falls back to every available store (the A4 behaviour), with
the reason in the rationale. The router never raises for a question; it raises only on
infrastructure failures (and lets ``QuotaPausedError`` propagate).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import date
from typing import Any, Final

from cardpilot.agent.prompts import Prompt, load_prompt
from cardpilot.agent.state import STORES, Store
from cardpilot.agent.synthesis import tokens_from_usage
from cardpilot.llm.client import LLMClient
from cardpilot.router.base import RouteDecision, complete_ranking

ROLE: Final = "router"
DEFAULT_PROMPT_VERSION: Final = 1

_STORE_ENUM: Final = {"type": "string", "enum": list(STORES)}


def router_json_schema() -> dict[str, Any]:
    """``--json-schema`` for the routing decision (flat, constant, every field required)."""
    return {
        "type": "object",
        "properties": {
            "rationale": {"type": "string", "description": "One short sentence on why."},
            "out_of_scope": {
                "type": "boolean",
                "description": "True only when no store can hold the answer.",
            },
            "stores": {
                "type": "array",
                "items": _STORE_ENUM,
                "description": "The stores to search, most important first.",
            },
            "ranking": {
                "type": "array",
                "items": _STORE_ENUM,
                "description": "All three stores, most to least likely to hold the answer.",
            },
            "sub_questions": {
                "type": "object",
                "properties": {store: {"type": "string"} for store in STORES},
                "required": list(STORES),
                "additionalProperties": False,
                "description": "Per-store sub-question, or an empty string for the full question.",
            },
        },
        "required": ["rationale", "out_of_scope", "stores", "ranking", "sub_questions"],
        "additionalProperties": False,
    }


def render_cards(cards: Sequence[Any]) -> str:
    """One line per covered card: name (id, issuer)."""
    return "\n".join(f"- {c.name} ({c.card_id}, issuer {c.issuer})" for c in cards)


def render_documents(sources: Sequence[Any]) -> str:
    """One line per source document: title (kind)."""
    return "\n".join(f"- {s.title} ({s.kind})" for s in sources)


def load_inventory() -> tuple[str, str]:
    """The covered cards and the documents, rendered for the system prompt."""
    from cardpilot.catalog.schema import load_target_cards
    from cardpilot.ingest.manifest import load_manifest

    return render_cards(load_target_cards()), render_documents(load_manifest())


def _stores(value: Any) -> list[Store]:
    if not isinstance(value, list):
        return []
    return [s for s in dict.fromkeys(value) if s in STORES]


def parse_decision(raw: Any, *, user_id: str | None) -> tuple[RouteDecision, list[str]]:
    """The model's JSON as a decision (without usage), and notes on anything repaired."""
    notes: list[str] = []
    has_user = user_id is not None
    allowed = [s for s in STORES if has_user or s != "sql"]
    if not isinstance(raw, dict):
        notes.append("invalid router output: not an object")
        return RouteDecision(
            stores=allowed, rationale="router output was invalid; querying every store"
        ), notes
    rationale = str(raw.get("rationale") or "").strip()
    ranking = [s for s in complete_ranking(_stores(raw.get("ranking"))) if s in allowed]
    if raw.get("out_of_scope") is True:
        return RouteDecision(out_of_scope=True, rationale=rationale, ranking=ranking), notes
    stores = _stores(raw.get("stores"))
    if not has_user and "sql" in stores:
        notes.append("sql dropped: no cardholder selected")
        stores = [s for s in stores if s != "sql"]
        if not stores and ranking:
            stores = [ranking[0]]
    if not stores:
        notes.append("no store chosen; querying every store")
        stores = allowed
    subs_raw = raw.get("sub_questions")
    subs: dict[Store, str] = {}
    if isinstance(subs_raw, dict):
        subs = {s: str(subs_raw[s]) for s in stores if isinstance(subs_raw.get(s), str)}
    return RouteDecision(
        stores=stores, sub_questions=subs, rationale=rationale, ranking=ranking
    ), notes


class LLMRouter:
    """Routes with one ``router``-role call; thread-safe (no mutable state after init)."""

    name = "llm"

    def __init__(
        self,
        client: LLMClient,
        *,
        as_of: date,
        cards: str,
        documents: str,
        prompt_version: int = DEFAULT_PROMPT_VERSION,
        role: str = ROLE,
    ) -> None:
        client.settings.role(role)  # fail fast on an unknown role
        self.client = client
        self.as_of = as_of
        self.role = role
        self.system_prompt: Prompt = load_prompt("router_system", prompt_version)
        self.user_prompt: Prompt = load_prompt("router", prompt_version)
        self._system_text = self.system_prompt.render(cards=cards, documents=documents)
        self._schema = router_json_schema()

    @classmethod
    def from_project(
        cls,
        client: LLMClient,
        *,
        as_of: date,
        prompt_version: int = DEFAULT_PROMPT_VERSION,
        role: str = ROLE,
    ) -> LLMRouter:
        cards, documents = load_inventory()
        return cls(
            client,
            as_of=as_of,
            cards=cards,
            documents=documents,
            prompt_version=prompt_version,
            role=role,
        )

    @property
    def prompt_id(self) -> str:
        return f"{self.system_prompt.id}+{self.user_prompt.id}"

    def render_user_prompt(self, question: str, *, user_id: str | None) -> str:
        return self.user_prompt.render(
            as_of=self.as_of.isoformat(),
            cardholder="yes" if user_id is not None else "no",
            question=question.strip(),
        )

    def route(self, question: str, *, user_id: str | None = None) -> RouteDecision:
        request = self.client.request_for(
            self.role,
            self.render_user_prompt(question, user_id=user_id),
            system=self._system_text,
            json_schema=self._schema,
        )
        started = time.perf_counter()
        result = self.client.complete(request, role=self.role)
        llm_ms = (time.perf_counter() - started) * 1000.0
        response = result.response
        decision, notes = parse_decision(response.structured, user_id=user_id)
        if notes:
            decision.rationale = "; ".join([decision.rationale, *notes]).strip("; ")
        return decision.model_copy(
            update={
                "llm_calls": 1,
                "tokens": tokens_from_usage(response.usage),
                "notional_usd": response.notional_cost_usd,
                "llm_ms": llm_ms,
                "cache_hit": result.cache_hit,
            }
        )


__all__ = [
    "DEFAULT_PROMPT_VERSION",
    "ROLE",
    "LLMRouter",
    "load_inventory",
    "parse_decision",
    "render_cards",
    "render_documents",
    "router_json_schema",
]
