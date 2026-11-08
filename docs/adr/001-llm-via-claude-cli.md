# ADR-001: Call Claude through the Claude Code CLI, sealed and cached

- **Status:** accepted (2026-11-08)

## Context

The project needs an LLM for routing, query generation, answer synthesis, an agent loop, data generation and judging. The only available access is a Claude subscription used through the Claude Code CLI; there is no API key. Subscription quota comes in rolling windows shared with interactive use, so a large experiment will not fit in one window.

## Decision

1. **Every call is a headless CLI call** (`claude -p --output-format json`). It is wrapped behind `LLMClient` and a LangChain `BaseChatModel` adapter (`ChatClaudeCLI`), so the rest of the code doesn't care how the model is reached.
2. **Calls are sealed**, so personal configuration cannot change model behaviour mid-experiment:
   - Flags: `--tools ""`, `--setting-sources ""`, `--strict-mcp-config`, `--disable-slash-commands`, `--no-session-persistence` and `--safe-mode`. A system prompt is always passed, which replaces the default one.
   - The child environment drops `ANTHROPIC_API_KEY` (which would switch billing to the paid API) and the parent session's `CLAUDE_CODE_*` variables. It sets `DISABLE_AUTOUPDATER=1`, which pins the CLI version (part of the cache key), and `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` (see Measurements).
   - The child runs from an empty directory, so no project `CLAUDE.md` or project memory is found.
   - The prompt goes in on stdin.
   - The response must report usage for the exact model requested. Aliases are rejected in config.
3. **A content-addressed cache** keyed on (model, effort, system prompt, prompt, JSON schema, CLI version) stores each response as soon as it succeeds. Re-running an experiment skips everything already done. That makes runs resumable across quota windows and lets experiment arms share identical sub-calls.
4. **Rate limits** trigger exponential backoff measured in minutes, then a clean `QuotaPausedError`.
5. **Structured output** uses the CLI's `--json-schema`. The CLI path has no native tool-calling API, so the agent picks tools by emitting schema-constrained JSON inside our own LangGraph loop.

## Why `--safe-mode`

- `--setting-sources ""` is documented for settings files only. Its help text says nothing about CLAUDE.md files, plugins or hooks.
- `--bare` would block them, but it only accepts API-key auth.
- `--safe-mode` explicitly disables these customisations and keeps subscription auth.

`cardpilot llm smoke` checks the seal with a canary. A `CLAUDE.md` with a behavioural instruction is placed in the working directory. A control call runs without `--safe-mode`, and the sealed call must not follow the instruction.

**Result (2026-11-08, CLI 2.1.301):** neither call followed the canary. Replacing the system prompt plus `--setting-sources ""` was already enough to keep the CLAUDE.md out. `--safe-mode` therefore stays as defence in depth, not as a fix for an observed leak. Because the canary runs on every smoke test, a CLI update that changes this behaviour would be caught.

## Measurements (2026-11-08, CLI 2.1.301)

From `cardpilot llm smoke`, `cardpilot llm dry-run` (46 live calls) and two small probes:

- **Fixed CLI context:** about 570 tokens per plain call, served from Claude's prompt cache after the first call. A linear fit over the dry run gives about 1.1k fixed input tokens per structured-output call. It also gives about 2.6 prompt characters per token for this domain's number-heavy text.
- **Auxiliary request (fixed):** by default, every call also triggered an auxiliary model request that re-read the whole prompt uncached. It showed up as `modelUsage` input far above the main request's input, plus about 16 extra output tokens.
  - `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` removes it, and the answer is identical.
  - On the dry run, input tokens per call halved (router 3.5k → 1.7k, synthesis 10.2k → 5.0k). Notional cost fell 29% on a Haiku probe.
  - `DISABLE_NON_ESSENTIAL_MODEL_CALLS=1` on its own did not remove it.
- **Structured output:** `--json-schema` adds one turn (`num_turns` = 2) but only about 8% to the cost of a plain call. Asking for JSON in the prompt costs about the same as a plain call.
- **Latency:** process start adds about 2 s per call. A trivial call takes about 3.4 s of wall clock against about 1.2 s reported by the CLI.
- **Budget:** measured per-call means project the planned experiment matrix to about 23M tokens (≈ $90 notional) for the must-have tier. All tiers come to about 38M tokens (≈ $148 notional). Both figures are before cache sharing between arms. Sonnet calls dominate the cost: Haiku 5.5 is about 1/18 as expensive per synthesis call ($0.0011 vs $0.0203).

## System prompts via file (2026-11-22, CLI 2.1.326)

Claude's prompt cache matches only up to a cache breakpoint, and a single user message has one at its end, so context shared across calls (schema cards, few-shot banks, rubrics) belongs in the system prompt. Linux caps one argv string at 128 KiB, so `claude_cli.run` now sends any system prompt over 32 KiB (UTF-8 bytes) as `--system-prompt-file <path>`. The file is a fresh 0600 file in its own 0700 temp directory (never the sandbox working directory) and is deleted after the call, including on errors and timeouts. Smaller prompts keep the exact `--system-prompt` argv form. The cache key depends only on the text, so cached responses stay valid. The hard cap is 2 MB.

Live check with `claude-haiku-5-5` (ledger `20261122-p32-sysprompt-file-probe`, cache bypassed): a 242 KB system prompt with a code word planted near its end.

| Call | Answer | Input | Cache write | Cache read | Output | Notional $ |
|---|---|---|---|---|---|---|
| 1 | `MARIGOLD-7341` (correct) | 2 | 94,331 | 0 | 12 | 0.0189 |
| 2 (same system prompt, different question) | `marigold-7341` (correct) | 2 | 598 | 93,736 | 8 | 0.0011 |

The second call read 99% of its input from the prompt cache and cost 1/18 as much as the first. `cardpilot llm smoke` passed afterwards.

## Consequences

- Each call spawns a process and carries fixed CLI context, so per-call latency is higher than a direct API call. **Token counts and call counts are the primary cost metrics.** Wall-clock latency is compared only between arms, and retrieval latency is measured separately.
- `total_cost_usd` from the CLI is a list-price estimate and is recorded as *notional* cost.
- CI cannot call Claude. Unit tests replace the CLI with a fake runner, and an evaluation smoke job replays a committed cache.
- A publicly hosted demo would serve other people from a personal subscription, so the project ships a recorded demo and local run instructions instead.
- Moving to the Anthropic API later means adding one backend behind `LLMClient`; nothing else changes.

## Alternatives considered

- **The Anthropic SDK with an API key:** the cleanest option, but not available.
- **Letting the CLI run its own agent loop** (built-in tools or MCP tools, `--max-turns`): the agent would become a black box we can't instrument or ablate. It is kept only as an optional comparison arm (E6).
