.PHONY: help install test test-unit test-integration eval eval-locomo eval-graph-dream eval-vault eval-ops lint serve publish
.DEFAULT_GOAL := help

help:
	@awk 'BEGIN {FS = ":.*##"}; \
		/^[a-zA-Z0-9_-]+:.*?##/ { printf "  %-20s %s\n", $$1, $$2 } \
		/^##@/ { printf "\n%s\n", substr($$0, 5) }' $(MAKEFILE_LIST)

##@ Setup
install: ## Install dependencies
	uv sync

##@ Testing
test: ## Run unit tests
	uv run pytest tests/unit/

test-unit: ## Run unit tests with verbose output
	uv run pytest tests/unit/ -v

test-integration: ## Run integration tests
	uv run pytest tests/integration/ -v -m integration

LME_DATA := tests/eval/longmemeval/data/longmemeval_s_cleaned.json
LME_URL := https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json

eval-data: $(LME_DATA) ## Download LongMemEval-S (~280 MB, not committed)

$(LME_DATA):
	mkdir -p $(dir $@)
	curl -fL --retry 3 -o $@.part $(LME_URL) && mv $@.part $@

eval: $(LME_DATA) ## Retrieval eval on LongMemEval-S (opt-in; EVAL_ARGS="--per-type 5")
	uv run python -m tests.eval.longmemeval.run $(EVAL_ARGS)

LOCOMO_DATA := tests/eval/locomo/data/locomo10.json
LOCOMO_URL := https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json

eval-locomo-data: $(LOCOMO_DATA) ## Download LoCoMo dataset (~2.5 MB, not committed)

$(LOCOMO_DATA):
	mkdir -p $(dir $@)
	curl -fL --retry 3 -o $@.part $(LOCOMO_URL) && mv $@.part $@

eval-locomo: $(LOCOMO_DATA) ## Retrieval & token-efficiency eval on LoCoMo (10 convs, 1,986 QA pairs)
	uv run python -m tests.eval.locomo.run $(EVAL_ARGS)

eval-graph-dream: ## Graph PPR, consolidation smoke test, outdated facts (EVAL_ARGS="--facts 200"; dream mode needs OPENAI_API_KEY)
	uv run python -m tests.eval.graph_and_dream.run $(EVAL_ARGS)

eval-vault: ## Synthetic zk + Obsidian vault eval, graph expansion on/off (EVAL_ARGS="--sizes 1000,5000")
	uv run python -m tests.eval.vault.run $(EVAL_ARGS)

eval-ops: ## Running costs: cold start, RSS, index time, edit-to-searchable, recall latency (EVAL_ARGS="--sizes 100,1000")
	uv run python -m tests.eval.ops.run $(EVAL_ARGS)

##@ Development
lint: ## Lint source and tests
	uv run ruff check src/ tests/

serve: ## Start the server
	uv run alaya

##@ Publishing
publish: ## Build distribution and check with twine
	uv build
	uv tool run twine check dist/*
