{% if cookiecutter.cxx_build_tool == "cmake" %}
FROM nvidia/cuda:12.6.2-devel-ubuntu22.04 AS builder
LABEL author="{{ cookiecutter.full_name | replace('\\', '\\\\') | replace('"', '\\"') }}"
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential ca-certificates cmake git && \
    rm -rf /var/lib/apt/lists/*
{% else %}
FROM nvidia/cuda:12.6.2-devel-ubuntu22.04 AS builder
LABEL author="{{ cookiecutter.full_name | replace('\\', '\\\\') | replace('"', '\\"') }}"
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential ca-certificates curl git tar unzip xz-utils && \
    rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://xmake.io/shget.text | bash
ENV PATH="/root/.local/bin:$PATH"
{% endif %}
WORKDIR /app

COPY . .

{% if cookiecutter.cxx_build_tool == "cmake" -%}
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel
{%- else -%}
RUN xmake --root -y
{%- endif %}

FROM nvidia/cuda:12.6.2-runtime-ubuntu22.04

LABEL author="{{ cookiecutter.full_name | replace('\\', '\\\\') | replace('"', '\\"') }}"

COPY --from=builder /app/build/bin/{{cookiecutter.project_slug}} /{{cookiecutter.project_slug}}

USER 65534:65534

ENTRYPOINT ["/{{cookiecutter.project_slug}}"]
