# Troubleshooting Guide for {{cookiecutter.project_slug}}

## `pnpm: command not found`

Install pnpm from <https://pnpm.io/installation> and verify with
`pnpm --version`. Alternatively install it with npm:

```bash
npm install -g pnpm@12.30.1
```

## `pnpm install --frozen-lockfile` fails

Run `pnpm install` locally and commit the updated `pnpm-lock.yaml`. The CI
workflow uses the frozen lockfile to guarantee reproducible installs.

## `prek: command not found`

Install prek from <https://prek.j178.dev/> and open a new shell. Verify with
`prek --version`.

## Git hooks are not running

Install the hooks from the project root:

```bash
make init
```

This runs `pnpm install` and `prek install` for the configured hook types.

## Tests fail on Windows

Ensure line endings are LF; the repository ships a `.editorconfig` that
enforces it. Run `pnpm lint` to catch formatting differences before pushing.
