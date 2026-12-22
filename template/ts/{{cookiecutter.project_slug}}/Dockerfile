{% set node_builder_digest = "@sha256:94e2ee3f505eff24c7ce2b866a6df9285f9652c42c9beefd1070ec3effc13e1f" if cookiecutter.node_version == "24" else "" %}
{% set node_runtime_digest = "@sha256:57701ab7c5e907b8a28c043c4ae5dad66156fc2016bc05602f07d688cf2c0202" if cookiecutter.node_version == "24" else "" %}
FROM node:{{cookiecutter.node_version}}-bookworm{{ node_builder_digest }} AS builder

WORKDIR /app

RUN npm install -g pnpm@12.30.1

COPY package.json pnpm-workspace.yaml pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile --ignore-scripts

COPY . .

RUN pnpm build

FROM builder AS validator

RUN pnpm test

FROM node:{{cookiecutter.node_version}}-bookworm-slim{{ node_runtime_digest }}

LABEL author="{{ cookiecutter.full_name | replace('\\', '\\\\') | replace('"', '\\"') }}"

WORKDIR /app

ENV NODE_ENV=production

COPY --from=validator /app/package.json ./
COPY --from=validator /app/dist ./dist

USER node

CMD ["node", "dist/index.js"]
