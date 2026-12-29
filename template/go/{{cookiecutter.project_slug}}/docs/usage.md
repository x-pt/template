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
Without it, Viper searches the platform user config directory
(`os.UserConfigDir()`) under `{{cookiecutter.project_slug}}/config.yaml`, then
`./config/config.yaml`. A missing configuration file is not an error; defaults
are used instead.

Configuration keys use the `{{ cookiecutter.project_slug | replace('-', '_') | upper }}_`
environment prefix with `.` and `-` replaced by `_`. For example,
`{{ cookiecutter.project_slug | replace('-', '_') | upper }}_APP_NAME` overrides
`app.name` in the config file. The root command prints the configured
`app.name` followed by the version.

## Commands and packages

Create new Cobra commands in `internal/cli/` and attach them to the root
command returned by `NewRootCmd`. Keep reusable packages under `internal/`.
The executable entry point stays in `cmd/{{cookiecutter.project_slug}}/main.go`;
`internal/cli` owns command behavior so it can be tested without calling
`os.Exit`.
