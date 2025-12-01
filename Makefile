.PHONY: help install sync test lint format check clean new-app new-package

help: ## Show this help message
	@echo "Crucible Monorepo - Available commands:"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install all workspace dependencies
	uv sync

sync: ## Sync all workspace dependencies
	uv sync --refresh

test: ## Run all tests
	uv run pytest

test-cov: ## Run tests with coverage
	uv run pytest --cov=apps --cov=packages --cov-report=html --cov-report=term

lint: ## Lint code with ruff
	uv run ruff check .

format: ## Format code with ruff
	uv run ruff format .

type-check: ## Type check with mypy
	uv run mypy apps/ packages/

check: lint type-check test ## Run all checks (lint, type-check, test)

clean: ## Clean up generated files
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf htmlcov/ .coverage 2>/dev/null || true
	@echo "Cleaned up generated files"

new-app: ## Create a new app (usage: make new-app NAME=my-app)
	@if [ -z "$(NAME)" ]; then \
		echo "Error: NAME is required. Usage: make new-app NAME=my-app"; \
		exit 1; \
	fi
	@bash scripts/new-app.sh $(NAME)

new-package: ## Create a new shared package (usage: make new-package NAME=my-package)
	@if [ -z "$(NAME)" ]; then \
		echo "Error: NAME is required. Usage: make new-package NAME=my-package"; \
		exit 1; \
	fi
	@bash scripts/new-package.sh $(NAME)

list-apps: ## List all apps
	@echo "Apps:"
	@ls -1 apps/ 2>/dev/null | grep -v "^\." | sed 's/^/  - /' || echo "  (no apps yet)"

list-packages: ## List all packages
	@echo "Packages:"
	@ls -1 packages/ 2>/dev/null | grep -v "^\." | sed 's/^/  - /' || echo "  (no packages yet)"

tree: ## Show monorepo structure
	@tree -L 3 -I '__pycache__|*.pyc|.git|.direnv|.pytest_cache|.mypy_cache|.ruff_cache|*.egg-info' .

