.PHONY: help init image run build test lint fmt compose-up compose-down clean
.DEFAULT_GOAL := help

APP_NAME := {{cookiecutter.project_slug}}
GOLANGCI_LINT_VERSION := v2.16.0
VERSION ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo {{cookiecutter.project_version}})
LDFLAGS := -s -w -X github.com/{{cookiecutter.__gh_slug}}/internal/cli.Version=$(VERSION)

# init
init:
	@go mod download
	@if command -v prek >/dev/null 2>&1; then \
		prek install; \
	else \
		echo "prek not found; skipping Git hook installation"; \
	fi

# build image
image:
	@docker image build -t $(APP_NAME) .

# run
run:
	@go run -ldflags="$(LDFLAGS)" ./cmd/$(APP_NAME)

# build
build:
	@mkdir -p bin
	@go build -trimpath -ldflags="$(LDFLAGS)" -o bin/$(APP_NAME) ./cmd/$(APP_NAME)

# test
test:
	@go test -v ./...

# lint
lint:
	@go vet ./...
	@test -z "$$(gofmt -l .)"
	@go run github.com/golangci/golangci-lint/v2/cmd/golangci-lint@$(GOLANGCI_LINT_VERSION) run ./...

# format
fmt:
	@go fmt ./...

# Start a compose service
compose-up:
	@docker compose -f ./compose.yml -p $(APP_NAME) up -d

# Shutdown a compose service
compose-down:
	@docker compose -f ./compose.yml down

# clean
clean:
	@rm -rf bin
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
