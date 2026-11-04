.DEFAULT_GOAL := help
UV ?= uv

help:  ## List the available targets
	@grep -E '^[a-zA-Z0-9_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-15s %s\n", $$1, $$2}'

setup:  ## Create .venv (Python 3.12) and install everything, with CUDA PyTorch (NVIDIA GPU)
	$(UV) sync --extra cu126

setup-cpu:  ## Same, with CPU-only PyTorch (no GPU; what CI uses)
	$(UV) sync --extra cpu

gpu-check:  ## Confirm PyTorch sees the GPU
	$(UV) run python -c "import torch; print(torch.__version__, 'CUDA', torch.version.cuda, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

services:  ## Start Neo4j and Qdrant and wait until they are healthy
	docker compose up -d --wait

services-down:  ## Stop the Docker services (data volumes are kept)
	docker compose down

lint:  ## Ruff lint and format check
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:  ## Auto-fix lint issues and format the code
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

typecheck:  ## mypy --strict on src/
	$(UV) run mypy

test:  ## Unit tests (no Docker, no live LLM calls)
	$(UV) run pytest -m "not integration and not live"

probes:  ## Store probe tests: vector, graph, KG (needs `make services`; loads the retrieval models, ~3 GB RAM; no LLM calls)
	$(UV) run pytest -m "integration and not live"

check: lint typecheck test  ## Everything CI runs

smoke:  ## LIVE: one call per model, structured output and the sealing canary
	$(UV) run cardpilot llm smoke

dry-run:  ## LIVE: ~50 representative calls; tokens per call and a budget projection
	$(UV) run cardpilot llm dry-run

usage:  ## Summarise the LLM usage ledger
	$(UV) run cardpilot llm usage

data:  ## Fetch, parse and chunk the source documents
	$(UV) run cardpilot data fetch
	$(UV) run cardpilot data parse
	$(UV) run cardpilot data chunk

synth:  ## Build the synthetic warehouse (DuckDB + Parquet) and labels, then re-check every statement
	$(UV) run cardpilot data synth

audit:  ## Audit every statement (writes audit_findings into the warehouse; re-run after synth) and score it
	$(UV) run cardpilot audit run
	$(UV) run cardpilot audit eval

models:  ## Download the retrieval models (~4 GB) and pin their revisions
	$(UV) run cardpilot models download

index:  ## Build the Qdrant collections (chunker x embedder; needs `make services`, `make models`)
	$(UV) run cardpilot index build
	$(UV) run cardpilot index status

kg:  ## Rebuild the Neo4j knowledge graph (needs `make services`); links from data/kg/, no LLM calls
	$(UV) run cardpilot kg build --no-llm
	$(UV) run cardpilot kg status

router:  ## Train + calibrate A6, the learned router, on the router-train split (grouped CV; no LLM; loads bge-base)
	$(UV) run python -m cardpilot.router.train

label:  ## Open the labeling app (human review tasks H1-H3) in your browser
	$(UV) run streamlit run app/label.py

label-h2:  ## H2 golden-set review on its own page (127.0.0.1:8503); same decisions file as the H2 tab
	$(UV) run streamlit run app/golden_review.py --server.port 8503 --server.address 127.0.0.1

api:  ## Serve the demo API on 127.0.0.1:8000 (POST /ask, SSE; arms load on first use, A5 ~3 GB RAM)
	$(UV) run cardpilot api serve

app:  ## Open the chat demo on 127.0.0.1:8502 (needs `make api` running)
	$(UV) run streamlit run app/streamlit_app.py --server.port 8502 --server.address 127.0.0.1

demo:  ## Start the demo API and the chat app together (Ctrl+C stops both)
	@trap 'kill 0' INT TERM; $(UV) run cardpilot api serve & \
	$(UV) run streamlit run app/streamlit_app.py --server.port 8502 --server.address 127.0.0.1; \
	kill 0

mcp:  ## Run the MCP server on stdio (CARDHOLDER=u0001 enables the SQL tools; see docs/mcp.md)
	@$(UV) run --quiet cardpilot mcp serve $(if $(CARDHOLDER),--user $(CARDHOLDER),)

rename:  ## Rename the project everywhere: make rename NAME=newname DISPLAY=Newname
	$(UV) run python scripts/rename_project.py $(NAME) --display $(DISPLAY)

.PHONY: help setup setup-cpu gpu-check services services-down lint format typecheck test probes check smoke dry-run usage data synth audit models index kg router label label-h2 api app demo mcp rename
