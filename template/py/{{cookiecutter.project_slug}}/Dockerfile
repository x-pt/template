{% set python_builder_digest = "@sha256:e49d39abd1c4bea92dcd5ef3fc2d7af4428bddae392507ab0e9fcca47dbe50d4" if cookiecutter.python_version == "3.14" else "" %}
{% set python_runtime_digest = "@sha256:4d84f2ac464feeb211ba2fdc3e8766446938404b01ab71b16171404119d20b85" if cookiecutter.python_version == "3.14" else "" %}
# Base image for building the virtual environment
FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

FROM python:{{cookiecutter.python_version}}-bookworm{{ python_builder_digest }} AS builder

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
FROM python:{{cookiecutter.python_version}}-slim-bookworm{{ python_runtime_digest }}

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
