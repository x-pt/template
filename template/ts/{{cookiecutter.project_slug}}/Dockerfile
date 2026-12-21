FROM node:{{cookiecutter.node_version}}-bookworm AS builder

WORKDIR /app

RUN corepack enable

COPY package.json pnpm-workspace.yaml pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile --ignore-scripts

COPY . .

RUN pnpm build

FROM builder AS validator

RUN pnpm test

FROM node:{{cookiecutter.node_version}}-bookworm-slim

LABEL author="{{cookiecutter.full_name}}"

WORKDIR /app

COPY --from=builder /app/package.json ./
COPY --from=builder /app/dist ./dist

CMD ["node", "dist/index.js"]
