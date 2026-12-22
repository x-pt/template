{% set go_digest = "@sha256:8a75a689dd0c842764e6df05ff6d8a06fd2c2824f3668352f747bef28e6b39fa" if cookiecutter.go_version == "1.27" else "" %}
FROM golang:{{cookiecutter.go_version}}-alpine{{ go_digest }} AS builder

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
