{% set node_digests = {
    "20": {"builder": "@sha256:8f693eaa7e0a8e71560c9a82b55fd54c2ae920a2ba5d2cde28bac7d1c01c9ba5", "runtime": "@sha256:2cf067cfed83d5ea958367df9f966191a942351a2df77d6f0193e162b5febfc0"},
    "22": {"builder": "@sha256:9e8b1147e80ab337b0f2f41bfac690fea276ca07260da6131096cee403152d63", "runtime": "@sha256:c88745c2d38bc82ba20d2bdfdb18423b1d2b8968dbcfc6dbae140044ed14b31e"},
    "24": {"builder": "@sha256:94e2ee3f505eff24c7ce2b866a6df9285f9652c42c9beefd1070ec3effc13e1f", "runtime": "@sha256:57701ab7c5e907b8a28c043c4ae5dad66156fc2016bc05602f07d688cf2c0202"}
} %}
{% set node_digest = node_digests[cookiecutter.node_version] %}
FROM node:{{cookiecutter.node_version}}-bookworm{{ node_digest["builder"] }} AS builder

WORKDIR /app

RUN npm install -g pnpm@12.30.1

COPY package.json pnpm-workspace.yaml pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile --ignore-scripts

COPY . .

RUN pnpm build

FROM builder AS validator

RUN pnpm test

FROM node:{{cookiecutter.node_version}}-bookworm-slim{{ node_digest["runtime"] }}

LABEL author="{{ cookiecutter.full_name | replace('\\', '\\\\') | replace('"', '\\"') }}"

WORKDIR /app

ENV NODE_ENV=production

COPY --from=validator /app/package.json ./
COPY --from=validator /app/dist ./dist

USER node

CMD ["node", "dist/index.js"]
