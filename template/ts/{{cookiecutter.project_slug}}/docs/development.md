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

## Check, lint, and format

```bash
pnpm check
pnpm format
```

`pnpm check` runs Oxfmt, Oxlint, and TypeScript type checking through Vite+.

## Type checking

```bash
pnpm typecheck
```

## Build

```bash
pnpm build
```

`vp pack` emits the ESM bundle and type declarations to `dist/`.

## Working with Git hooks

Husky runs the hooks configured for the project:

- `commit-msg`: validates conventional commit messages with commitlint.
- `pre-commit`: runs `vp staged` checks on staged files using `vite.config.ts`.
