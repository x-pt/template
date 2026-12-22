# Contributing

First off, thank you for considering contributing to X Project Template.

If your contribution is not straightforward, please first discuss the change you
wish to make by creating a new issue before making the change.

One of the project goals is to be easy to understand so, especially for GitHub
Actions, try to keep things simple and to add comments whenever this is not
possible.

## Development

Repository tooling uses `uv`; the Python version is pinned in `.python-version` and installed automatically by `uv`.

```bash
make init
make check
```

Useful targets:

- `make init` — install dependencies and prek hooks
- `make gen-config` — regenerate template `cookiecutter.json` files after changing variables
- `make lint` — run Ruff formatting/linting and rumdl
- `make type` — run ty
- `make test` — run pytest
- `make check` — run all checks
- `make cliff` — update `CHANGELOG.md` with git-cliff (requires the `git-cliff` CLI)

Template post-generation hooks run inside the user's Cookiecutter Python. Keep them compatible with the template's minimum supported Python version (currently 3.14+) and avoid relying on the repository's Python 3.15 tooling environment.

## Reporting issues

Before reporting an issue on the
[issue tracker](https://github.com/x-pt/template/issues),
please check that it has not already been reported by searching for some related
keywords.

Try to use a clear title, and describe your problem with complete sentences.

## Pull requests

Try to do one pull request per change.

See [Introduce Cookiecutter](https://github.com/x-pt/template/pull/13)
as an example.
