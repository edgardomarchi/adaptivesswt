# Development tasks. Every target runs through uv (https://docs.astral.sh/uv/).

PACKAGE := adaptivesswt
EXTRAS ?= --extra plot
export MPLBACKEND ?= Agg
PART ?= patch

.DEFAULT_GOAL := help

.PHONY: help
help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(firstword $(MAKEFILE_LIST)) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-16s\033[0m %s\n", $$1, $$2}'

.PHONY: install
install: ## Create .venv from uv.lock (with the plot extra)
	uv sync --locked $(EXTRAS)

.PHONY: check
check: ## Run the linter and the format check
	uv run --locked ruff check .
	uv run --locked ruff format --check .

.PHONY: test
test: ## Run the test suite
	uv run --locked $(EXTRAS) pytest

.PHONY: ci
ci: check test ## Run what the CI runs

.PHONY: reference-table
reference-table: ## Regenerate the reference MSE tables v0.4 and v0.5 (must not change)
	uv run --locked $(EXTRAS) python scripts/reference_mse_table.py
	git diff --exit-code tests/data/mse_v0.4.json docs/latex/mse_table_v0.4.tex \
		tests/data/mse_v0.5.json docs/latex/mse_table_v0.5.tex

.PHONY: docs
docs: ## Build the Sphinx documentation
	cd docs && $(MAKE) html

.PHONY: version
version: ## Bump the version in pyproject.toml and uv.lock (PART=patch|minor|major)
	uv version --bump $(PART)

.PHONY: build
build: ## Build the wheel and the sdist into dist/
	uv build

.PHONY: clean
clean: ## Delete generated and temporary files
	rm -rf .cache htmlcov cov.xml dist build docs/_build
	find $(PACKAGE) scripts tests -type d -name '__pycache__' -prune -exec rm -rf {} +
