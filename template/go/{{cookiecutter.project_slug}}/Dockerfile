FROM golang:{{cookiecutter.go_version}}-alpine AS builder

WORKDIR /app

COPY go.mod go.sum ./
RUN go mod download

COPY . .
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-w -s" -o /app/bin/{{cookiecutter.project_slug}} .

FROM gcr.io/distroless/static-debian12

LABEL author="{{cookiecutter.full_name}}"

COPY --from=builder /app/bin/{{cookiecutter.project_slug}} /{{cookiecutter.project_slug}}

ENTRYPOINT ["/{{cookiecutter.project_slug}}"]
