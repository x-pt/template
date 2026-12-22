{% set go_digests = {
    "1.23": "@sha256:383395b794dffa5b53012a212365d40c8e37109a626ca30d6151c8348d380b5f",
    "1.24": "@sha256:8bee1901f1e530bfb4a7850aa7a479d17ae3a18beb6e09064ed54cfd245b7191",
    "1.25": "@sha256:1ae0735f00daffa3aaf1363a5184c0d2dc55c78e3db4ec70241cdac97bf84b59",
    "1.26": "@sha256:4d2cf55d41880773be5cf6ad35fbdd53d3555d44e476a7892594482eac973bbe",
    "1.27": "@sha256:8a75a689dd0c842764e6df05ff6d8a06fd2c2824f3668352f747bef28e6b39fa"
} %}
FROM golang:{{cookiecutter.go_version}}-alpine{{ go_digests[cookiecutter.go_version] }} AS builder

WORKDIR /app

COPY go.mod go.sum ./
RUN go mod download

COPY . .
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-w -s" -o /app/bin/{{cookiecutter.project_slug}} .

FROM gcr.io/distroless/static-debian12:nonroot@sha256:afa5c872c891853ca7fcf1f12c3edb23f7eeef36189728842dd51042ff57f7ab

LABEL author="{{ cookiecutter.full_name | replace('\\', '\\\\') | replace('"', '\\"') }}"

COPY --from=builder /app/bin/{{cookiecutter.project_slug}} /{{cookiecutter.project_slug}}

USER nonroot:nonroot

ENTRYPOINT ["/{{cookiecutter.project_slug}}"]
