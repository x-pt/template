# Development Guide for {{cookiecutter.project_slug}}

## Prerequisites

- Node.js {{cookiecutter.node_version}}+
- pnpm

## Setup

```bash
make init
```

This installs dependencies and configures the prek Git hooks when `prek` is
available. You can also run the hooks directly with:

```bash
prek run --all-files
```

## Tests

```bash
pnpm test
```

## Lint and format

```bash
pnpm lint
pnpm format
```

## Type checking

```bash
pnpm exec tsc --noEmit
```

## Build

```bash
pnpm build
```

The compiled JavaScript and type declarations are written to `dist/`.

## Working with Git hooks

Prek runs the hooks configured in `prek.toml`:

- `commit-msg`: validates conventional commit messages with commitizen.
- `pre-commit`: runs Biome and file hygiene hooks on staged files.
