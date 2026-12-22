# Troubleshooting Guide for {{cookiecutter.project_slug}}

## `uv: command not found`

Install uv from <https://docs.astral.sh/uv/getting-started/installation/> and
open a new shell. Verify with `uv --version`.

## Tests fail with a coverage warning

The test configuration measures coverage for
`{{cookiecutter.package_name}}`. If you rename the package directory, update
`--cov` in `pytest.toml` and `[run]` in `.coveragerc.toml` accordingly.

## Git hooks are not running

Install the hooks from the project root:

```bash
make init
```

This runs `uv sync` and `prek install` for the configured hook types.

## Docker health check fails

The container serves a JSON status response (`{"status": "ok"}`) on port
`8000`. Make sure the port mapping in `compose.yml` matches the port used by
the application, then check the container logs with `docker compose logs`.
