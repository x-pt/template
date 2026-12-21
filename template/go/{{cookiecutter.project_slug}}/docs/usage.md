# Usage Guide for {{cookiecutter.project_slug}}

`{{cookiecutter.project_slug}}` is a Cobra-based Go CLI scaffold. Running the
binary without arguments prints the application name and version.

## Run locally

```bash
make run
```

## Build and run the binary

```bash
make build
./bin/{{cookiecutter.project_slug}}
```

## Configuration

The root command accepts `--config <path>` for an explicit configuration file.
Without it, Viper searches:

- `$HOME/.config/{{cookiecutter.project_slug}}/config.yaml`
- `./config/config.yaml`

Environment variables are also read through Viper. A missing configuration file
is not an error; defaults are used instead.

## Add commands

Create new Cobra commands in `cmd/` and attach them to `rootCmd` in `init()`.
Keep reusable packages under `internal/`.
