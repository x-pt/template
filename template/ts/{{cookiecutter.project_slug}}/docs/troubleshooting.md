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

## Git hooks are not running

Husky installs hooks during `pnpm install` when a `.git` directory exists.
Reinstall them with:

```bash
pnpm exec husky
```

Set `HUSKY=0` to skip hook installation temporarily, for example in CI.

## Tests fail on Windows

Ensure line endings are LF; the repository ships a `.editorconfig` that
enforces it. Run `pnpm lint` to catch formatting differences before pushing.
