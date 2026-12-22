{% if cookiecutter.crate_type == "bin" -%}
.PHONY: help init build run test fmt clippy doc image compose-up compose-down clean
{%- else -%}
.PHONY: help init build test fmt clippy doc clean
{%- endif %}
.DEFAULT_GOAL := help

APP_NAME := {{cookiecutter.project_slug}}

# Init git hooks
init:
	@if command -v prek >/dev/null 2>&1; then \
		prek install --hook-type commit-msg --hook-type pre-commit --hook-type pre-push; \
	else \
		echo "prek not found; skipping Git hook installation"; \
	fi

# Build the project
build:
	@cargo build --release

{% if cookiecutter.crate_type == "bin" -%}
# Run the project
run:
	@cargo run

{% endif -%}
# Run tests
test:
	@cargo test

# Format code
fmt:
	@cargo fmt

# Run clippy
clippy:
	@cargo clippy --all-targets --all-features --workspace -- -D warnings

# Generate documentation
doc:
	@cargo doc --no-deps

# Build image
{%- if cookiecutter.crate_type == "bin" %}
image:
	@docker image build -t $(APP_NAME) .

# Start a compose service
compose-up:
	@docker compose -f ./compose.yml -p $(APP_NAME) up -d

# Shutdown a compose service
compose-down:
	@docker compose -f ./compose.yml down
{%- endif %}

# Clean build artifacts
clean:
	@cargo clean
{%- if cookiecutter.crate_type == "bin" %}
	-@docker compose -f ./compose.yml down -v
	-@docker image rm -f $(APP_NAME)
{%- endif %}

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
