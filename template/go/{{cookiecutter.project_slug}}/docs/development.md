# Development Guide for {{cookiecutter.project_slug}}

## Prerequisites

- Go {{cookiecutter.go_version}} or newer
- GNU Make
- Optional: Docker and Docker Compose

## Setup

```bash
make init
```

This downloads the Go module dependencies declared in `go.mod`.

## Build

```bash
make build
```

The binary is written to `bin/{{cookiecutter.project_slug}}`.

## Run

```bash
make run
```

## Test

```bash
make test
```

## Lint and format

```bash
make fmt
make lint
```

`make fmt` formats packages with `go fmt ./...`. `make lint` runs `go vet ./...`,
`gofmt`, and `golangci-lint`. The repository ships a `.pre-commit-config.yaml`
configuration; `make init` installs hooks when `prek` is available.

## Project layout

- `main.go`: executable entry point.
- `cmd/`: Cobra commands and configuration initialization.
- `internal/`: private application packages.
- `docs/`: usage, development, and troubleshooting guides.
