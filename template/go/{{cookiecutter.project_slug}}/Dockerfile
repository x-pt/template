FROM golang:{{cookiecutter.go_version}}-alpine AS builder

ARG VERSION={{cookiecutter.project_version}}

WORKDIR /app

COPY go.mod go.sum ./
RUN go mod download

COPY . .
RUN CGO_ENABLED=0 go build -trimpath \
    -ldflags="-w -s -X github.com/{{cookiecutter.__gh_slug}}/internal/cli.Version=${VERSION}" \
    -o /app/bin/{{cookiecutter.project_slug}} ./cmd/{{cookiecutter.project_slug}}

FROM gcr.io/distroless/static-debian13:nonroot

LABEL author="{{ cookiecutter.full_name | replace('\\', '\\\\') | replace('"', '\\"') }}"

COPY --from=builder /app/bin/{{cookiecutter.project_slug}} /{{cookiecutter.project_slug}}

USER nonroot:nonroot

ENTRYPOINT ["/{{cookiecutter.project_slug}}"]
