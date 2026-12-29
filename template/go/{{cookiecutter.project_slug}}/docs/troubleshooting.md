# Troubleshooting Guide for {{cookiecutter.project_slug}}

## `missing go.sum entry`

Run `make init` (or `go mod tidy`) to download modules and update `go.sum`.

## `go: command not found`

Install Go {{cookiecutter.go_version}} or newer from <https://go.dev/dl/> and
verify with `go version`.

## Unexpected configuration values

Use `--config <path>` to select a configuration file explicitly and verify
that its keys match the documented environment prefix and `app.name` setting.
Invalid configuration files are reported by the command and exit non-zero.

## Build fails on Windows

Use the Go toolchain directly, for example:

```bash
go build -o bin/ .
```

`make` commands require GNU Make and a POSIX-compatible shell (for example Git
Bash or MSYS2) to be available. You can always use the Go toolchain directly.
