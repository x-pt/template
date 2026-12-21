# Development Guide for {{cookiecutter.project_slug}}

## Prerequisites

- Node.js {{cookiecutter.node_version}}+
- pnpm

## Setup

```bash
pnpm install
```

This installs dependencies and configures the Husky Git hooks.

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

- `commit-msg`: validates conventional commit messages with commitlint.
- `pre-commit`: runs `lint-staged` on staged files.
