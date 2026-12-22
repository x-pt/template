FROM golang:{{cookiecutter.go_version}}-alpine AS builder

WORKDIR /app

COPY go.mod go.sum ./
RUN go mod download

COPY . .
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-w -s" -o /app/bin/{{cookiecutter.project_slug}} .

FROM gcr.io/distroless/static-debian13:nonroot

LABEL author="{{ cookiecutter.full_name | replace('\\', '\\\\') | replace('"', '\\"') }}"

COPY --from=builder /app/bin/{{cookiecutter.project_slug}} /{{cookiecutter.project_slug}}

USER nonroot:nonroot

ENTRYPOINT ["/{{cookiecutter.project_slug}}"]
