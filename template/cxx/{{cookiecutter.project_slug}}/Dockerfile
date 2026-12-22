FROM debian:bookworm-slim@sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c AS builder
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

# Copy source code
COPY . .

# Build the project
{% if cookiecutter.cxx_build_tool == "cmake" -%}
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel
{%- else -%}
RUN xmake --root -y
{%- endif %}

# Runtime stage (glibc + libstdc++ compatible with debian:bookworm)
FROM gcr.io/distroless/cc-debian12:nonroot@sha256:9dac0a79194e45a7da0158a9c6da57b217585af0786db3845d1f0ec1a0dd182f

COPY --from=builder /app/build/bin/{{cookiecutter.project_slug}} /{{cookiecutter.project_slug}}

USER nonroot:nonroot

CMD ["/{{cookiecutter.project_slug}}"]
