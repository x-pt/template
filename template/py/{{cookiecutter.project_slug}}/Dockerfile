# Base image for building the virtual environment
FROM ghcr.io/astral-sh/uv:0.14 AS uv

FROM python:{{cookiecutter.python_version}}-bookworm AS builder

COPY --from=uv /uv /uvx /bin/

WORKDIR /app

COPY . .

# Validate build and tests with development dependencies
RUN uv sync
RUN make build && make test

# Trim the virtual environment to runtime dependencies only
RUN uv sync --no-dev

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

HEALTHCHECK --start-period=30s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/', timeout=2)"

USER 65534:65534

CMD ["python", "src/{{cookiecutter.package_name}}/app.py"]
