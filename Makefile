.PHONY: help init gen-config lint type test check cliff
.DEFAULT_GOAL := help

# init
init:
	@uv sync
	@uv run prek install --skip template/ --hook-type commit-msg --hook-type pre-commit --hook-type pre-push

# Generate cookiecutter.json from common definition
gen-config:
	@uv run python scripts/generate_cookiecutter_json.py

# Lint Python scripts and Markdown
lint:
	@uv run ruff format --check scripts tests
	@uv run ruff check scripts tests
	@uv run rumdl check .

# Type check Python scripts and tests
type:
	@uv run ty check scripts tests

# Run repository tests
test:
	@uv run pytest

# Run all repository checks
check: lint type test

# Update the changelog
cliff:
	@git cliff -o CHANGELOG.md

# Show help
help:
	@echo ""
	@echo "Usage:"
	@echo "    make [target]"
	@echo ""
	@echo "Targets:"
	@awk '/^[a-zA-Z\-_0-9]+:/ \
	{ \
		helpMessage = match(lastLine, /^# (.*)/); \
		if (helpMessage) { \
			helpCommand = substr($$1, 0, index($$1, ":")-1); \
			helpMessage = substr(lastLine, RSTART + 2, RLENGTH); \
			printf "\033[36m%-22s\033[0m %s\n", helpCommand,helpMessage; \
		} \
	} { lastLine = $$0 }' $(MAKEFILE_LIST)
