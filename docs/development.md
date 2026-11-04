# Development guide

## Prerequisites

- [uv](https://docs.astral.sh/uv/), which manages Python 3.12 and every dependency.
- Docker with Compose, for Neo4j and Qdrant.
- The [Claude Code](https://claude.com/claude-code) CLI, signed in. Every LLM call runs through `claude -p`; there is no API key anywhere in the project.
- Optional but recommended: an NVIDIA GPU for the embedders and the reranker. A driver supporting CUDA 12.6+ (≥ 560) is enough.
- Memory: ~8 GB free for the full stack (Neo4j, Qdrant, PyTorch models, 2–3 CLI processes). Under WSL, set `memory=8GB` or more in `%UserProfile%\.wslconfig`. Building the documents, catalog and synthetic data alone needs ~3 GB.

## Setup

```bash
make setup              # .venv with Python 3.12 + all dependencies, CUDA PyTorch (uv sync --extra cu126)
# or: make setup-cpu    # same with CPU-only PyTorch (no GPU; what CI uses)
make gpu-check          # PyTorch version, CUDA version and the GPU it sees
cp .env.example .env    # set NEO4J_PASSWORD
make services           # start Neo4j (7474/7687) and Qdrant (6333), wait until healthy
make check              # ruff + mypy + unit tests
```

PyTorch and sentence-transformers live in two mutually exclusive extras, `cu126` and `cpu`, so CI never downloads CUDA. **Don't run a bare `uv sync`**: it removes whatever isn't in the base dependencies, including PyTorch. `uv run` doesn't, so everyday commands are safe. PyTorch is pinned to 2.14.1, the newest release with a CUDA 12.x build (the CUDA 13 builds need driver ≥ 580).

### Pinning the Claude CLI

Every cache key includes the CLI version, so a CLI update invalidates the whole response cache. The copy bundled with the VS Code extension updates itself. For runs whose cache matters, point `CARDPILOT_LLM__BINARY` (in `.env`) at a binary that doesn't change, e.g. a copy kept under `~/.local/share/cardpilot-tools/claude-<version>/claude`. `make smoke` prints the version in use.

## Everyday commands

| Command | What it does |
|---|---|
| `make check` | Lint, type-check and unit tests, exactly as CI runs them |
| `make format` | Auto-fix lint issues and format the code |
| `make smoke` | **Live.** One short call per model, a structured-output call and a sealing canary |
| `make dry-run` | **Live.** ~50 representative calls; reports tokens per call and projects the experiment budget |
| `make usage` | Summarise the LLM usage ledger |
| `make services-down` | Stop the containers (data volumes are kept) |

Run `make help` for the full list.

## The LLM layer (`src/cardpilot/llm/`)

| Module | Role |
|---|---|
| `claude_cli.py` | Builds and runs one sealed `claude -p` call and parses its JSON result |
| `cache.py` | Content-addressed SQLite cache, keyed on model, effort, system prompt, prompt, schema and CLI version |
| `ledger.py` | Append-only JSONL record of every request, for budgeting |
| `client.py` | `LLMClient`: cache → live call (bounded concurrency, backoff, clean pause) → ledger |
| `chat_model.py` | `ChatClaudeCLI`, a LangChain chat model on top of `LLMClient`, with structured output via `--json-schema` |
| `smoke.py` | Live smoke test, sealing canary and dry run |

How a call is sealed, and why: [ADR-001](adr/001-llm-via-claude-cli.md).

**Roles.** Models are chosen per *role* in `configs/default.yaml` (router, synthesis, judge, ...). Always use explicit model IDs such as `claude-sonnet-5-5`. Aliases are rejected because they are not reproducible.

**Quota.** Calls draw on a Claude subscription with rolling usage limits. The cache makes every run resumable: re-running skips calls that already succeeded. Two kinds of limit are handled differently:

- Transient limits (429, 529 overloaded): the client backs off exponentially (minutes, not seconds), then raises `QuotaPausedError`.
- Usage windows ("You've hit your session limit · resets 7:10pm (Europe/Bucharest)"): the client parses the reset time and sleeps until just after it, if that's within 6 hours, at most twice per call. Otherwise, e.g. for a weekly limit, it raises `QuotaPausedError` naming the reset time.

Either way the run stops cleanly instead of failing halfway, and long jobs save each result as soon as it exists.

**Replay mode.** `CARDPILOT_LLM__MODE=replay` serves responses from the cache only and fails on a miss, so evaluation code can be rerun on a warm cache without any LLM access.

## Configuration

Defaults live in `configs/default.yaml`. Override any value with an environment variable named `CARDPILOT_<SECTION>__<KEY>` (for example `CARDPILOT_LLM__MAX_CONCURRENCY=2`). Paths are relative to the repository root.

## Tests

- `tests/unit/` is fast, with no Docker, no network and no live LLM calls; a fake runner replaces the CLI.
- Tests marked `integration` need `make services`. Tests marked `live` spend real quota. Both are excluded from `make test` and CI.

## Renaming

The project name appears in three forms: `cardpilot` (package, CLI, folders), `CardPilot` (prose) and `CARDPILOT` (environment-variable prefix). To rename everything:

```bash
uv run python scripts/rename_project.py <newname> --display <Display>   # add --dry-run to preview
```

Then rename the repository folder and run `make setup`.

## Conventions

- Type everything (`mypy --strict` on `src/`) and use Pydantic models at boundaries. Read settings only through `cardpilot.config`.
- Rebuildable data (`data/raw`, `data/processed`, `cache/`, `runs/`) is gitignored. Third-party documents are fetched by script and never committed.
