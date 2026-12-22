{% set python_digests = {
    "3.10": {"builder": "@sha256:f72a86806f92fe13a49f49aeca1db0b19ea5cf4a0470b842a01b0e14314945b8", "runtime": "@sha256:5be5aaecb962a41567bc8041f1e9e3432cb085b037fe057f9a562630b2e4b370"},
    "3.11": {"builder": "@sha256:59ce5371bb6eb927616f5882ac7a38a9230df547ef128c25f2e52327c2639fc6", "runtime": "@sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254"},
    "3.12": {"builder": "@sha256:1881c05f01b230414fa4b1fc23f0ac4890a34d1ebdfddbf8e06324dc0bf02ff3", "runtime": "@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2"},
    "3.13": {"builder": "@sha256:13fd93ea124518ab0c504b2eabd13e11d22706a958c82c0091b0399f22c2f82f", "runtime": "@sha256:e7eb637a371cde6969075753238611dfda78dc9eeea4b5790708ebf4f1addee7"},
    "3.14": {"builder": "@sha256:e49d39abd1c4bea92dcd5ef3fc2d7af4428bddae392507ab0e9fcca47dbe50d4", "runtime": "@sha256:4d84f2ac464feeb211ba2fdc3e8766446938404b01ab71b16171404119d20b85"}
} %}
{% set python_digest = python_digests[cookiecutter.python_version] %}
# Base image for building the virtual environment
FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

FROM python:{{cookiecutter.python_version}}-bookworm{{ python_digest["builder"] }} AS builder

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
FROM python:{{cookiecutter.python_version}}-slim-bookworm{{ python_digest["runtime"] }}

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
