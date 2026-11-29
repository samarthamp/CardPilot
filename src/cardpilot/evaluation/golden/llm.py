"""LLM steps of the golden-set builders: structured calls, the critic and the paraphraser.

Every call goes through :class:`~cardpilot.llm.client.LLMClient` (cached, ledgered). The large
shared context of a batch group (chunks, clause versions, the corpus inventory) is in the system
prompt and only the per-batch part is in the user prompt, so the calls of one group read the
system prefix from Claude's prompt cache. The JSON schemas are constants for the same reason.

A failed batch (anything except a quota pause) is logged and leaves its items without a verdict
(flag ``critic_missing``) or without output; :class:`~cardpilot.llm.client.QuotaPausedError`
propagates so the command stops cleanly and a re-run resumes from the cache.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Final

from cardpilot.agent.prompts import Prompt, load_prompt
from cardpilot.evaluation.golden.draft import REASON_CODES, Candidate
from cardpilot.llm.client import LLMClient, QuotaPausedError

log = logging.getLogger(__name__)

PROMPT_VERSION: Final = 1
CRITIC_BATCH: Final = 12

_VALUE_TYPES: Final = ["text", "number", "set", "bool", "date"]

T1_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "chunk_id": {"type": "string"},
                    "question": {"type": "string"},
                    "answer": {"type": "string"},
                    "value_type": {"type": "string", "enum": _VALUE_TYPES},
                    "value_json": {"type": "string"},
                    "support_quote": {"type": "string"},
                },
                "required": [
                    "chunk_id",
                    "question",
                    "answer",
                    "value_type",
                    "value_json",
                    "support_quote",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}

T4_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "seed_id": {"type": "string"},
                    "question": {"type": "string"},
                    "answer": {"type": "string"},
                    "value_type": {"type": "string", "enum": _VALUE_TYPES},
                    "value_json": {"type": "string"},
                    "as_of_date": {"type": "string"},
                    "quote_old": {"type": "string"},
                    "quote_new": {"type": "string"},
                },
                "required": [
                    "seed_id",
                    "question",
                    "answer",
                    "value_type",
                    "value_json",
                    "as_of_date",
                    "quote_old",
                    "quote_new",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}

PARAPHRASE_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "question": {"type": "string"}},
                "required": ["id", "question"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}

CRITIC_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "verdict": {"type": "string", "enum": ["keep", "reject"]},
                    "reason_code": {"type": "string", "enum": ["NONE", *REASON_CODES]},
                    "note": {"type": "string"},
                },
                "required": ["id", "verdict", "reason_code", "note"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}


def prompt(name: str) -> Prompt:
    return load_prompt(name, PROMPT_VERSION)


def prompt_ids(*names: str) -> dict[str, str]:
    """``{name: "<name>.v1@<sha8>"}`` for the README and item metadata."""
    out = {}
    for name in names:
        p = prompt(name)
        out[name] = f"{p.id}@{p.sha256[:8]}"
    return out


@dataclass
class CallStats:
    calls: int = 0
    live: int = 0
    failed: int = 0


def structured(
    client: LLMClient,
    role: str,
    *,
    system: str,
    user: str,
    schema: Mapping[str, Any],
    stats: CallStats | None = None,
) -> Any:
    """One structured call; returns the parsed object."""
    request = client.request_for(role, user, system=system, json_schema=schema)
    result = client.complete(request, role=role)
    if stats is not None:
        stats.calls += 1
        stats.live += 0 if result.cache_hit else 1
    return result.response.structured


def run_batches[T, R](
    fn: Callable[[T], R], batches: Sequence[T], *, workers: int
) -> list[R | BaseException]:
    """Run ``fn`` over the batches in parallel (order kept). A quota pause is re-raised after
    every batch finished; other failures come back as the exception in that slot."""
    if not batches:
        return []

    def safe(batch: T) -> R | BaseException:
        try:
            return fn(batch)
        except QuotaPausedError as exc:
            return exc
        except Exception as exc:  # one bad batch must not lose the others
            log.exception("golden batch failed")
            return exc

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(batches)))) as pool:
        results = list(pool.map(safe, batches))
    for r in results:
        if isinstance(r, QuotaPausedError):
            raise r
    return results


def chunked[T](items: Sequence[T], size: int) -> list[list[T]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


# ---------------------------------------------------------------------------------------------
# Critic
# ---------------------------------------------------------------------------------------------


def critic_system(qtype: str, context: str) -> str:
    rules = prompt(f"golden_critic_rules_{qtype.lower()}").render()
    return prompt("golden_critic_system").render(type_rules=rules, context=context)


def render_for_critic(c: Candidate, extra: Mapping[str, Any] | None = None) -> str:
    body: dict[str, Any] = {
        "id": c.local_id,
        "question": c.question,
        "reference_answer": c.answer,
        "value_type": c.value_type,
        "value": c.value,
    }
    if extra:
        body.update(extra)
    return json.dumps(body, ensure_ascii=False, indent=1)


def critique(
    client: LLMClient,
    qtype: str,
    groups: Sequence[tuple[str, Sequence[Candidate]]],
    *,
    render: Callable[[Candidate], str],
    batch_size: int = CRITIC_BATCH,
    stats: CallStats | None = None,
) -> None:
    """Send every not-yet-rejected candidate through the critic, one system prompt per group.

    ``groups`` pairs a shared context (inserted into the system prompt) with its candidates.
    Verdicts land in ``meta.critic``; a reject verdict rejects the candidate (stage ``critic``).
    """
    user_prompt = prompt("golden_critic")
    jobs: list[tuple[str, list[Candidate]]] = []
    for context, members in groups:
        system = critic_system(qtype, context)
        live = [c for c in members if not c.rejected]
        jobs.extend((system, batch) for batch in chunked(live, batch_size))

    def run(job: tuple[str, list[Candidate]]) -> list[dict[str, Any]]:
        system, batch = job
        user = user_prompt.render(qtype=qtype, items="\n\n".join(render(c) for c in batch))
        out = structured(
            client, "critic", system=system, user=user, schema=CRITIC_SCHEMA, stats=stats
        )
        verdicts = out.get("verdicts", []) if isinstance(out, dict) else []
        return [v for v in verdicts if isinstance(v, dict)]

    results = run_batches(run, jobs, workers=client.settings.max_concurrency)
    for (_, batch), result in zip(jobs, results, strict=True):
        if isinstance(result, BaseException):
            if stats is not None:
                stats.failed += 1
            for c in batch:
                c.flag("critic_missing")
            continue
        apply_verdicts(batch, result)


def apply_verdicts(batch: Sequence[Candidate], verdicts: Sequence[Mapping[str, Any]]) -> None:
    by_id = {str(v.get("id")): v for v in verdicts}
    for c in batch:
        v = by_id.get(c.local_id)
        if v is None:
            c.flag("critic_missing")
            continue
        verdict = str(v.get("verdict"))
        code = str(v.get("reason_code", "NONE"))
        note = str(v.get("note", "")).strip()
        c.meta["critic"] = {"verdict": verdict, "reason_code": code, "note": note}
        if verdict == "reject":
            reason = code if code in REASON_CODES else "AMBIGUOUS"
            c.reject("critic", reason, note or "rejected without a note")
