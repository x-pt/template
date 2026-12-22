FROM nvidia/cuda:12.6.2-devel-ubuntu22.04@sha256:1c253f721b28b27c924677493c8ed45812c1b1a562bca828c144683b444e7298 AS builder
LABEL author="{{ cookiecutter.full_name | replace('\\', '\\\\') | replace('"', '\\"') }}"
{% if cookiecutter.cxx_build_tool == "cmake" %}
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential ca-certificates cmake git && \
    rm -rf /var/lib/apt/lists/*
{% else %}
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential ca-certificates curl git libreadline-dev tar unzip xz-utils && \
    rm -rf /var/lib/apt/lists/*
ARG XMAKE_VERSION=v3.1.3
RUN curl -fsSL "https://github.com/xmake-io/xmake/releases/download/${XMAKE_VERSION}/xmake-${XMAKE_VERSION}.gz.run" -o /tmp/xmake.run \
    && echo "8c22d5e30632157fa0d19a1fc1dc64ff6009f08bc3d3ea6a5847444c22e77b97  /tmp/xmake.run" | sha256sum -c - \
    && mkdir -p /tmp/xmake \
    && sh /tmp/xmake.run --noexec --quiet --target /tmp/xmake \
    && cd /tmp/xmake \
    && ./configure \
    && make --no-print-directory -j"$(nproc)" \
    && make --no-print-directory install PREFIX=/usr/local \
    && rm -rf /tmp/xmake /tmp/xmake.run
{% endif %}
WORKDIR /app

COPY . .

{% if cookiecutter.cxx_build_tool == "cmake" -%}
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel
{%- else -%}
RUN xmake --root -y
{%- endif %}

FROM nvidia/cuda:12.6.2-runtime-ubuntu22.04@sha256:b4506fed312e533afe2fc310e789744a9f4f5bd25d999c1ae2a2025fc48ee223

LABEL author="{{ cookiecutter.full_name | replace('\\', '\\\\') | replace('"', '\\"') }}"

COPY --from=builder /app/build/bin/{{cookiecutter.project_slug}} /{{cookiecutter.project_slug}}

USER 65534:65534

ENTRYPOINT ["/{{cookiecutter.project_slug}}"]
