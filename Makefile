.DEFAULT_GOAL := help
.PHONY: help setup up down data tasks nb export test test-integration lint format check clean

-include .env
export

# Two weeks of the shop's clickstream: enough rows for the bots' products to stand out.
FROM ?= 2026-01-25
TO   ?= 2026-02-07
# The server reads the files itself: ./data is mounted into its container.
GEN  := uv run python -m clickstream_gen --out data
CLI  := uv run python -m pyspark_joins_and_skew

help: ## Show available targets
	@grep -hE '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-17s %s\n", $$1, $$2}'

setup: ## Install the locked dependencies into .venv
	uv sync

.env:
	cp .env.example .env

up: .env ## Start the Spark 4 Connect server
	mkdir -p data/spark-events
	docker compose up -d --wait

down: ## Stop the server (its event logs stay in data/spark-events)
	docker compose down

data: ## Write the event files of days FROM..TO and the products with clickstream-gen
	$(GEN) --from $(FROM) --to $(TO)

tasks: ## Stages and final joins of the last query on the server, from its event log
	$(CLI) tasks

nb: ## Open the notebooks in marimo (needs make up)
	uv run marimo edit notebooks

export: ## Run the notebooks and write them as HTML into docs/, for GitHub Pages (needs make up and make data)
	mkdir -p docs && touch docs/.nojekyll
	for nb in notebooks/[0-9]*.py; do \
	  uv run marimo export html "$$nb" -o "docs/$$(basename "$$nb" .py).html" -f || exit 1; \
	done
	{ echo '<!DOCTYPE html><html><head><meta charset="utf-8"><title>$(notdir $(CURDIR)) notebooks</title></head><body>'; \
	  echo '<h1>$(notdir $(CURDIR))</h1><p>The notebooks, run and exported. Source: <a href="https://github.com/jjabuk/$(notdir $(CURDIR))">github.com/jjabuk/$(notdir $(CURDIR))</a></p><ul>'; \
	  for nb in notebooks/[0-9]*.py; do \
	    name=$$(basename "$$nb" .py); \
	    title=$$(grep -m1 -E '^ *# ' "$$nb" | sed -E 's/^ *# //'); \
	    echo "<li><a href=\"$$name.html\">$$title</a></li>"; \
	  done; \
	  echo '</ul></body></html>'; } > docs/index.html

test: ## Unit tests (no server needed)
	uv run pytest -q

test-integration: ## Integration tests on the running server (make up, make data)
	uv run pytest -q -m integration

lint: ## Lint with ruff
	uv run ruff check .

format: ## Format with ruff
	uv run ruff format .

check: lint test ## Lint, format check and unit tests
	uv run ruff format --check .

clean: ## Remove generated data, event logs and caches
	rm -rf data .pytest_cache .ruff_cache
