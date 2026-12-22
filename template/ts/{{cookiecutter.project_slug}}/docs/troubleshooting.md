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

## `vp: command not found`

Run Vite+ commands through the project scripts (`pnpm check`, `pnpm test`,
`pnpm build`) or directly with `pnpm exec vp`. Vite+ requires Node.js 22.18+, 24.11+, or 26+.

## Git hooks are not running

Husky installs hooks during `pnpm install` when a `.git` directory exists.
Reinstall them with:

```bash
pnpm exec husky
```

Set `HUSKY=0` to skip hook installation temporarily, for example in CI.

## Tests fail on Windows

Ensure line endings are LF; the repository ships a `.editorconfig` that
enforces it. Run `pnpm check` to catch formatting and lint differences before
pushing.
