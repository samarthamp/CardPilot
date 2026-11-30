# CardPilot

CardPilot is an agentic copilot for the Indian credit-card ecosystem. It answers questions that need three kinds of knowledge:

- **Text:** RBI regulations and card terms and conditions, in a vector store (Qdrant)
- **Relationships:** cards, rewards, fees and versioned regulation clauses, in a knowledge graph (Neo4j)
- **Numbers:** a user's statements and transactions, in a SQL warehouse (DuckDB)

The core of the project is a **benchmark of knowledge-access strategies**: single-store pipelines, a routed LangGraph workflow, an autonomous ReAct agent and a learned router. They are compared per question type on accuracy, token cost and latency, with confidence intervals and paired significance tests.

## Results (golden set v1: 301 questions, frozen)

Seven architectures were run on the same 301 questions in six types, with Claude Opus 5.5 at medium effort. Accuracy is shown with Wilson 95% CIs; full tables, tests and caveats are in [docs/results.md](docs/results.md), and why things fail is in [docs/failure_analysis.md](docs/failure_analysis.md).

| Architecture | Accuracy | Lookup | Relational | Aggregation | Temporal | Compositional | Unanswerable | $ per correct |
|---|---|---|---|---|---|---|---|---|
| A1 vector RAG | 43.5 [38.0, 49.2] | **87.9** | 27.1 | 0.0 | 77.8 | 0.0 | 100 | 0.109 |
| A2 knowledge graph | 54.2 [48.5, 59.7] | 75.9 | **96.6** | 0.0 | 77.8 | 0.0 | 95.3 | 0.094 |
| A3 text-to-SQL | 45.8 [40.3, 51.5] | 0.0 | 0.0 | **98.2** | 0.0 | 69.5 | 100 | 0.030 |
| A4 all stores, no routing | 90.7 [86.9, 93.5] | 96.6 | 88.1 | 98.2 | 96.3 | 74.6 | 95.3 | 0.106 |
| **A5 LLM-routed workflow** | **90.0 [86.1, 92.9]** | 93.1 | 91.5 | 98.2 | 92.6 | 69.5 | 100 | **0.081** |
| A8 oracle router (upper bound) | 90.7 [86.9, 93.5] | 87.9 | 96.6 | 98.2 | 92.6 | 72.9 | 100 | 0.059 |
| **A9 ReAct agent** | **94.7 [91.5, 96.7]** | 94.8 | 91.5 | 98.2 | 96.3 | **89.8** | 100 | 0.149 |

**Findings**
- **Each store wins its own question type** (RQ1): vector wins lookups, the graph relational questions, SQL aggregations. A router keeps nearly all of each specialist's strength.
- **Agent autonomy buys +4.7 pp over the routed workflow** (exact McNemar, p_Holm = 0.013), almost all on compositional questions (89.8 vs 69.5). The price is 1.6× the LLM calls and 1.8× the cost per correct answer.
  - The failure analysis traces the edge to one mechanism: on late-fee questions, the agent issues a follow-up SQL query for the previous statement, which the routed workflow never fetches.
- **Routing is not the bottleneck:** an oracle router is no better (90.7%), and neither is querying every store (90.7%). Routing mainly buys safer abstention (F1 96.6 vs 87.2) and lower cost.
- **A cheap learned router** (embeddings + logistic regression, 0 LLM calls) matches the gold routes in **87%** of cases, against 73% for the LLM router (RQ3, routing agreement only).
- **Retrieval (E0):** reranking is the biggest lever (T1 nDCG@10 0.34 → 0.57 for BM25), and structural chunks beat fixed-size ones.

**Limits.**
- The transaction warehouse is synthetic.
- The corpus is closed-world: 45 documents.
- Human verification: H1 (card catalog, 97.2% extraction precision), and H2 on the LLM-drafted questions; templated gold is computed by code.
- The free-text judge was validated on a small set.
- One model family.

## Quickstart (development)

Prerequisites:
- [uv](https://docs.astral.sh/uv/)
- Docker with Compose
- The [Claude Code](https://claude.com/claude-code) CLI, signed in. Every LLM call goes through `claude -p`, so no API key is needed.

```bash
make setup                 # Python 3.12 venv + dependencies (CUDA PyTorch; `make setup-cpu` without a GPU)
cp .env.example .env       # then set NEO4J_PASSWORD
make services              # Neo4j + Qdrant
make check                 # lint, type-check, unit tests
make smoke                 # live: a few short Claude calls that verify the LLM layer
```

More detail is in [docs/development.md](docs/development.md).

## Run the demo

A local chat demo of the copilot: pick a synthetic cardholder, ask a question, watch progress stream in, and inspect every citation (document passage with a link to the original page, graph node, or your own SQL row with the query that produced it) and the trace (route, sub-questions, SQL/Cypher, LLM calls, tokens, notional cost, latency).

```bash
make services   # Neo4j + Qdrant
make api        # FastAPI on http://127.0.0.1:8000 (POST /ask streams server-sent events)
make app        # Streamlit chat on http://127.0.0.1:8502 (in a second terminal)
# or both at once: make demo
```

- **Local only.** Both servers bind to 127.0.0.1; there is no hosted demo.
- **Arms load on first use.** The first question to A5 (the default) loads the retrieval models (~3 GB RAM, about a minute). A6 needs the learned router: `make router` trains it locally (no LLM calls).
- **Live calls.** Questions not already in the LLM cache call `claude -p` and use subscription quota. A usage-limit error comes back as an error event with the reset time; the API never waits for the reset.
- **Endpoints:** `POST /ask` `{question, user_id, arm?, thread_id?}`, `GET /users`, `GET /arms`, `GET /health`. For example: `curl -N -X POST localhost:8000/ask -H 'content-type: application/json' -d '{"question": "What is the late payment fee on HDFC Millennia?", "user_id": "u0439"}'`.
- **Follow-ups** are kept per conversation in the UI, but each question is answered on its own: the pipelines do not see earlier turns.

## Build the stores and rerun the benchmark

The verified catalog, the graph links and golden set v1 are committed; everything else is rebuilt locally.

```bash
make data       # fetch, parse and chunk the 45 source documents
make synth      # synthetic cardholders, transactions and statements (DuckDB)
make audit      # statement audit (writes audit_findings into the warehouse)
make models     # download the retrieval models (~4 GB)
make index      # Qdrant collections
make kg         # Neo4j knowledge graph
make router     # train the learned router (A6)

uv run cardpilot eval run configs/experiments/e1.yaml   # live: ~5k Claude calls across 7 arms; resumable
uv run cardpilot eval judge e1 && uv run cardpilot eval summarize e1
```

## Repository layout

```
app/         Streamlit apps: labeling (`make label`) and the chat demo (`make app`)
configs/     settings (models per role, paths) and experiment configs; override with CARDPILOT_* env vars
data/        source manifest, verified card catalog, graph links (documents are fetched, never committed)
docs/        results, failure analysis, development guide, MCP guide, decision records (docs/adr/)
evals/       golden set v1 (frozen), router-train split, and experiment summaries (evals/results/)
notebooks/   EDA of the synthetic warehouse
scripts/     utilities (rename_project.py)
src/cardpilot/   llm/ ingest/ catalog/ synth/ audit/ stores/ retrieval/ kg/ router/ agent/
             guardrails/ api/ mcp_server/ evaluation/
tests/       unit tests (no Docker, no live LLM calls) and integration probes (need `make services`)
```

## License

[MIT](LICENSE)
