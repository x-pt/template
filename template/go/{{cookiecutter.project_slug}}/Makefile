.PHONY: help init image run build test lint clean
.DEFAULT_GOAL := help

APP_NAME := {{cookiecutter.project_slug}}

# init
init:
	@go mod download

# build image
image:
	@docker image build -t $(APP_NAME) .

# run
run:
	@go run .

# build
build:
	@mkdir -p bin
	@go build -trimpath -ldflags="-w -s" -o bin/ .

# test
test:
	@go test -v ./...

# lint
lint:
	@go vet ./...
	@test -z "$$(gofmt -l .)"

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
