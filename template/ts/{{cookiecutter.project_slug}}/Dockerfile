FROM node:{{cookiecutter.node_version}}-bookworm AS builder

WORKDIR /app

RUN npm install -g pnpm@12.30.1

COPY package.json pnpm-workspace.yaml pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile --ignore-scripts

COPY . .

RUN pnpm build

FROM builder AS validator

RUN pnpm test

FROM node:{{cookiecutter.node_version}}-bookworm-slim

LABEL author="{{ cookiecutter.full_name | replace('\\', '\\\\') | replace('"', '\\"') }}"

WORKDIR /app

ENV NODE_ENV=production

COPY --from=validator /app/package.json ./
COPY --from=validator /app/dist ./dist

USER node

CMD ["node", "dist/index.mjs"]
