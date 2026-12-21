# Usage Guide for {{cookiecutter.project_slug}}

`{{cookiecutter.project_slug}}` provides a small set of arithmetic helpers from
`{{cookiecutter.package_name}}` and a minimal HTTP server example.

## Arithmetic helpers

```python
from {{cookiecutter.package_name}} import add, divide, multiply, subtract

assert add(1, 2) == 3
assert subtract(5, 3) == 2
assert multiply(2, 4) == 8
assert divide(10, 2) == 5.0
```

`divide` raises `ValueError` when the divisor is zero.

## HTTP server example

Run the example server:

```bash
uv run python src/{{cookiecutter.package_name}}/app.py
```

The server listens on port `8000` by default. Override the port in code by
calling `run_server(port=...)` from `{{cookiecutter.package_name}}.app`.
