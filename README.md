[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](CODE_OF_CONDUCT.md)

# X Project Template

A [**Cookiecutter**](https://github.com/cookiecutter/cookiecutter)-based template designed to serve as a robust starting point for most startup projects hosted on GitHub.

This template aims to streamline the initial setup and provide a solid foundation for new projects, ensuring best practices are followed from the start.

Visit our [website](https://x-pt.github.io) for more details.

## Features

- **Clean and Modular Structure**: Predefined directory structure to keep your code organized.
- **CI/CD Integration**: Pre-configured GitHub Actions workflows for automated testing and deployment.
- **Pre-configured Linters**: Integrated with language-appropriate linters and type checkers.
- **Docker Support**: Ready-to-use Dockerfile and Docker Compose setup for easy containerization.
- **Customizable Templates**: Modify to fit your project’s specific needs with minimal effort.

## Getting Started

### Prerequisites

- Python 3.10+
- [Cookiecutter](https://cookiecutter.readthedocs.io/en/latest/installation.html) 2.7+ (verified with 2.7.1)
- Optional: `uv` for running repository checks and `make` targets

### Available Templates

This repository contains 6 sub-templates. After running `cookiecutter`, you will be prompted to select one:

| Template | Description                   | Key Options                               |
| -------- | ----------------------------- | ----------------------------------------- |
| `cuda`   | CUDA project with CMake/XMake | `cxx_build_tool`, `cuda_standard_version` |
| `cxx`    | C++ project with CMake/XMake  | `cxx_build_tool`, `cxx_standard_version`  |
| `go`     | Go project                    | `go_version` (default `1.27`)             |
| `py`     | Python project                | `python_version` (default `3.14`)         |
| `rs`     | Rust project                  | `crate_type` (`bin`/`lib`)                |
| `ts`     | TypeScript project            | `node_version` (default `24`)             |

Version options are validated against supported sets: Python `3.10`-`3.14`, Go
`1.23`-`1.27`, and Node.js `22` or `24`. Docker base images use clear version
tags.

### Usage

To generate a new project, run `cookiecutter` and select a template from the prompt:

```bash
cookiecutter gh:x-pt/template
```

You will be prompted to:

1. **Select a template** (cuda, cxx, go, py, rs, ts)
2. **Enter project details** (name, slug, description, version, author info, etc.)
3. **Configure template-specific options** (e.g., `cxx_build_tool`, `crate_type`, etc.)

Example selecting the Python template non-interactively:

```bash
cookiecutter --no-input --directory template/py -o my-project gh:x-pt/template
```

### Template-Specific Details

**C++ / CUDA** — Choose between CMake and XMake as the build system.
The selected build tool's files are kept; the other is removed. C++ dependencies
are resolved with CMake FetchContent or XMake packages instead of vendored
headers, CMake presets cover debug/release builds, and C++/CUDA sources are
checked with `clang-format`. CUDA tests skip GPU-dependent cases automatically
when no CUDA device is available.

**Rust** — Choose between `bin` (executable) and `lib` (library) crate type.
The unused entry point (`main.rs` or `lib.rs`) is removed. Git hooks are
managed with `husky-rs`. Library crates do not include Docker files.

**Python** — Uses uv and its `uv_build` backend for dependency management and
packaging, ruff for linting, ty for type checking, pytest with coverage for
tests, and prek for Git hooks.

**Go** — Standard Go module layout with `cmd/`, `internal/`, and `docs/`.
Includes `go.sum`, Cobra/Viper wiring, and a root command test.

**TypeScript** — Uses Vite+ (Vite, Vitest, Oxlint, Oxfmt, tsdown, tsrs) with a
committed pnpm lockfile, Husky for Git hooks, and commitlint for commit checks.

## Example Project

Check out an example project generated with this template:

- [Example for C++ with CMake](https://github.com/x-pt/example-cxx-cmake)
- [Example for C++ with XMake](https://github.com/x-pt/example-cxx-xmake)
- [Example for CUDA with CMake](https://github.com/x-pt/example-cuda-cmake)
- [Example for CUDA with XMake](https://github.com/x-pt/example-cuda-xmake)
- [Example for Golang](https://github.com/x-pt/example-go)
- [Example for Python](https://github.com/x-pt/example-py)
- [Example for Rust](https://github.com/x-pt/example-rs)
- [Example for TypeScript](https://github.com/x-pt/example-ts)

## For Template Maintainers

The 6 sub-templates share common cookiecutter variables (project name, slug,
author, etc.) defined in a single source of truth. To regenerate all
`cookiecutter.json` files after modifying the common definition or adding a new
template:

```bash
make gen-config
```

This runs `scripts/generate_cookiecutter_json.py`, which merges the common
variable definitions in the script with per-template overrides and writes
`cookiecutter.json` for each sub-template. Tests fail when the committed JSON
files are out of sync with the generator.

Set up the repository tooling and run all checks:

```bash
make init   # uv sync + install prek hooks
make check  # ruff format --check, ruff check, rumdl check, ty check, pytest
```

All hooks across sub-templates follow a consistent pattern: template-specific
cleanup (e.g., removing unused build files) followed by `git init -b main` with
standardized error handling. Root, Python, Go, C++, and CUDA templates use
`.pre-commit-config.yaml` with native `builtin` hooks plus commitizen and
language plugins (rumdl for prek-managed templates, clang-format for
C++/CUDA, ruff/ty/uv for Python, and golangci-lint for Go), and run hooks in
CI via `j178/prek-action`;
TypeScript uses Husky with commitlint and Vite+ staged checks, while Rust uses
`husky-rs` with standalone `.husky` scripts.

Pull requests are validated by `.github/workflows/ci.yml`: repository checks,
prek hooks, template generation for every configured variant, per-language
build/test smoke runs, Compose validation, and Docker builds plus runtime smoke
tests for the CPU-based templates. After CI passes on `main`,
`.github/workflows/cd.yaml` regenerates the example repositories.

## Contributing

We welcome contributions! Please see our [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on how to contribute to this project.

## Security

Please report vulnerabilities privately according to [SECURITY.md](SECURITY.md).

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE.md) file for details.
