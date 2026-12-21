# Base image for building the virtual environment
FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

FROM python:{{cookiecutter.python_version}}-bookworm AS builder

COPY --from=uv /uv /uvx /bin/

WORKDIR /app

COPY . .

# Create a runtime-only virtual environment (uses uv.lock when committed)
RUN uv sync --no-dev

# Separate stage for validation (build and test)
FROM builder AS validator

RUN uv sync
RUN make build && make test

# Final image for running the application
FROM python:{{cookiecutter.python_version}}-slim-bookworm

LABEL author="{{ cookiecutter.full_name | replace('\\', '\\\\') | replace('"', '\\"') }}"

ENV PATH="/app/.venv/bin:$PATH" \
    HOST=0.0.0.0 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Copy the runtime environment and application code
COPY --from=builder /app/.venv /app/.venv
COPY src ./src
COPY --from=validator /app/dist /app/dist

HEALTHCHECK --start-period=30s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/', timeout=2)"

USER 65534:65534

CMD ["python", "src/{{cookiecutter.package_name}}/app.py"]
