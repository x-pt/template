.PHONY: help init build run test image compose-up compose-down clean
.DEFAULT_GOAL := help

APP_NAME := {{cookiecutter.project_slug}}

# init
init:
	@if command -v prek >/dev/null 2>&1; then \
		prek install --hook-type commit-msg --hook-type pre-commit --hook-type pre-push; \
	else \
		echo "prek not found; skipping Git hook installation"; \
	fi

# compile and build
build:
{%- if cookiecutter.cxx_build_tool == "cmake" %}
	@cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
	@cmake --build build --parallel
{%- else %}
	@xmake --root -y
{%- endif %}

# run
run: build
	@./build/bin/$(APP_NAME)

# test
test: build
	@./build/bin/$(APP_NAME)-tests

# build image
image:
	@docker image build -t $(APP_NAME) .

# Start a compose service
compose-up:
	@docker compose -f ./compose.yml -p $(APP_NAME) up -d

# Shutdown a compose service
compose-down:
	@docker compose -f ./compose.yml down

# Clean build artifacts
clean:
	@rm -rf build
	-@docker compose -f ./compose.yml down -v
	-@docker image rm -f $(APP_NAME)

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
