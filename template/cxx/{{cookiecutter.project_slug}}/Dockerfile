{% if cookiecutter.cxx_build_tool == "cmake" %}
FROM debian:bookworm-slim AS builder
LABEL author="{{ cookiecutter.full_name | replace('\\', '\\\\') | replace('"', '\\"') }}"
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential ca-certificates cmake git && \
    rm -rf /var/lib/apt/lists/*
{% else %}
FROM debian:bookworm-slim AS builder
LABEL author="{{ cookiecutter.full_name | replace('\\', '\\\\') | replace('"', '\\"') }}"
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential ca-certificates curl git tar unzip xz-utils && \
    rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://xmake.io/shget.text | bash
ENV PATH="/root/.local/bin:$PATH"
{% endif %}
WORKDIR /app

# Copy source code
COPY . .

# Build the project
{% if cookiecutter.cxx_build_tool == "cmake" -%}
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel
{%- else -%}
RUN xmake --root -y
{%- endif %}

# Runtime stage (glibc + libstdc++ compatible with debian:bookworm)
FROM gcr.io/distroless/cc-debian12:nonroot

COPY --from=builder /app/build/bin/{{cookiecutter.project_slug}} /{{cookiecutter.project_slug}}

USER nonroot:nonroot

CMD ["/{{cookiecutter.project_slug}}"]
