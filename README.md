# X Project Template

<div align="center">

**Production-ready Cookiecutter templates for modern GitHub projects.**

[![CI](https://github.com/x-pt/template/actions/workflows/ci.yml/badge.svg)](https://github.com/x-pt/template/actions/workflows/ci.yml)
[![Website](https://img.shields.io/badge/Website-x--pt.github.io-blueviolet?style=flat-square&logo=github)](https://x-pt.github.io)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE.md)
[![Cookiecutter](https://img.shields.io/badge/Powered%20by-Cookiecutter-D4AA00?style=flat-square&logo=cookiecutter&logoColor=white)](https://github.com/cookiecutter/cookiecutter)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen?style=flat-square)](CONTRIBUTING.md)

[Quick Start](#quick-start) · [Templates](#available-templates) · [Examples](#live-examples) · [Maintainers](#for-template-maintainers)

</div>

## Overview

X Project Template is a [Cookiecutter](https://github.com/cookiecutter/cookiecutter)-based collection of six opinionated starter templates for projects hosted on GitHub. Pick a language, answer a few prompts, and get a repository with modern tooling, CI/CD, quality gates, container support, and release automation configured from the first commit.

Visit [x-pt.github.io](https://x-pt.github.io) for project updates.

## Highlights

- **Six curated stacks** — Python, Go, Rust, TypeScript, C++, and CUDA, each with modern defaults and clear conventions.
- **Modern toolchains from day one** — uv + `uv_build`, Rust 2024, Vite+, CMake FetchContent/XMake packages, GolangCI-Lint v2, ruff, ty, clippy, and clang-format.
- **Consistent developer experience** — every template ships a `Makefile` with predictable `init`, `build`, `test`, `lint`, `image`, and `clean` workflows where applicable.
- **Quality gates & automation** — GitHub Actions CI, prek/Husky/husky-rs Git hooks, commitizen/commitlint, rumdl, Renovate without digest pinning, and git-cliff release notes.
- **Container & release ready** — multi-stage Dockerfiles and Compose files for runnable projects, with CPU image smoke tests in CI.
- **Single source of truth** — shared Cookiecutter fields are generated and tested, and live example repositories stay in sync automatically after CI passes.

## Quick Start

### Prerequisites

- [uv](https://docs.astral.sh/uv/) — manages Python and Cookiecutter automatically
- Alternatively, install Python 3.14+ and [Cookiecutter](https://cookiecutter.readthedocs.io/en/latest/installation.html) 2.7+ (verified with 2.7.1) manually

### Generate a project

```bash
# Recommended: run without a global install
uvx cookiecutter gh:x-pt/template

# Or install Cookiecutter once
uv tool install cookiecutter
cookiecutter gh:x-pt/template
```

Cookiecutter prompts you to choose one of `cuda`, `cxx`, `go`, `py`, `rs`, or `ts`, followed by common project metadata and template-specific options.

### Non-interactive generation

```bash
# Generate a Python project using defaults
uvx cookiecutter --no-input --directory template/py -o . gh:x-pt/template

# Choose a specific variant
uvx cookiecutter --no-input --directory template/rs -o . gh:x-pt/template crate_type=lib
```

## Available Templates

| Template | Stack & tooling                                                                  | Key options                                                                                 |
| -------- | -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| `py`     | `uv` · `uv_build` · ruff · ty · pytest + coverage · prek                         | `python_version` (`3.14`–`3.15`, default `3.15`)                                            |
| `go`     | Go modules · Cobra · Viper · GolangCI-Lint v2 · GoReleaser · prek                | `go_version` (`1.26`–`1.27`, default `1.27`)                                                |
| `rs`     | Rust 1.100+ · Rust 2024 · Cargo · rustfmt · clippy · husky-rs                    | `crate_type` (`bin` / `lib`)                                                                |
| `ts`     | Vite+ (Vite, Vitest, Oxlint, Oxfmt, tsdown, tsrs) · pnpm · Husky · commitlint    | `node_version` (`22` / `24` / `26`, default `26`)                                           |
| `cxx`    | CMake Presets / XMake · FetchContent/packages · GoogleTest · clang-format · prek | `cxx_build_tool`, `cxx_standard_version` (`11`–`26`, default `20`)                          |
| `cuda`   | CUDA 13.3.1 · CMake / XMake · CUDA C++ · GoogleTest · clang-format · prek        | `cxx_build_tool`, `cxx_standard_version`, `cuda_standard_version` (`11`–`20`, default `17`) |

Docker base images use readable version tags, and Renovate is configured with `pinDigests: false` to keep dependency versions clear.

## What Gets Generated

The generated layout varies by language, but every project follows the same principles:

```text
my-project/
├── .github/workflows/       # CI, Docker, release, and repository automation
├── .pre-commit-config.yaml  # prek hooks (or .husky/ for TypeScript/Rust)
├── Dockerfile + compose.yml # multi-stage container setup where applicable
├── Makefile                 # consistent init/build/test/lint/image targets
├── docs/ + README.md        # usage, development, and troubleshooting guides
└── ...                      # language sources, tests, and project metadata
```

## Template Details

### Python

- Managed with `uv` and the native `uv_build` backend; `src/` package layout and `uv`-managed virtual environments.
- `ruff` formatting/linting, `ty` type checking, and `pytest` with coverage reports.
- prek hooks with builtin, commitizen, rumdl, ruff, ty, and uv plugins; multi-stage Dockerfile and Compose setup; small HTTP server example.

### Go

- Standard Go module layout with a thin `cmd/<project>/main.go`, `internal/cli`, `internal/config`, and `docs/`.
- `gofmt`, `go vet`, GolangCI-Lint v2, prek hooks, behavior tests, and ldflags version injection.
- GoReleaser builds cross-platform release archives and checksums on version tags.
- Multi-stage distroless Docker image and Compose setup; `go.sum` is committed.

### Rust

- Rust 2024 edition with rustfmt 2024 style, clippy warnings as errors, and `unsafe_code = "forbid"`.
- Choose a `bin` or `lib` crate; Git hooks are managed with `husky-rs`.
- Binaries include a multi-stage distroless Docker image, Compose setup, and cross-platform release builds.

### TypeScript

- Unified Vite+ toolchain: Vite, Vitest, Oxlint, Oxfmt, tsdown, and tsrs.
- Strict TypeScript, ESM output, Vitest coverage, pnpm with a committed lockfile, Husky, and commitlint.
- Node.js 22, 24, or 26 support with multi-stage Dockerfile and Compose setup.

### C++

- Choose CMake (with `debug`/`release` presets) or XMake.
- Dependencies (`spdlog`, `cxxopts`, `cpp-httplib`, and GoogleTest) are resolved through CMake FetchContent or XMake packages instead of vendored headers.
- clang-format and prek hooks; C++11 through C++26 support; multi-stage Dockerfile and Compose setup.

### CUDA

- CMake or XMake builds with CUDA C++ separated compilation.
- GoogleTest suite with automatic GPU-test skipping when no CUDA device is available.
- clang-format and prek hooks; multi-stage CUDA Dockerfile and Compose setup.

## Live Examples

Every template variant has a generated example repository you can inspect before scaffolding:

| Template | Examples                                                                                                  |
| -------- | --------------------------------------------------------------------------------------------------------- |
| `py`     | [example-py](https://github.com/x-pt/example-py)                                                          |
| `go`     | [example-go](https://github.com/x-pt/example-go)                                                          |
| `rs`     | [example-rs](https://github.com/x-pt/example-rs)                                                          |
| `ts`     | [example-ts](https://github.com/x-pt/example-ts)                                                          |
| `cxx`    | [CMake](https://github.com/x-pt/example-cxx-cmake) · [XMake](https://github.com/x-pt/example-cxx-xmake)   |
| `cuda`   | [CMake](https://github.com/x-pt/example-cuda-cmake) · [XMake](https://github.com/x-pt/example-cuda-xmake) |

## For Template Maintainers

The six sub-templates share common Cookiecutter variables (project name, slug, author, and more) defined in a single source of truth. Repository tooling targets Python 3.15+ (pinned in `.python-version`), which `uv` installs automatically. Post-generation hooks run inside the user's Cookiecutter Python, so they must remain compatible with Python 3.14+.

### Repository layout

```text
template/<lang>/                 # Cookiecutter templates and post-generation hooks
scripts/generate_cookiecutter_json.py  # shared cookiecutter.json generator
tests/                           # template integrity and generation tests
.github/configs/                 # non-interactive inputs used by CI and examples
.github/workflows/               # CI, example sync, release, and repository automation
```

### Common tasks

```bash
make init        # uv sync + install prek hooks
make check       # ruff, rumdl, ty, and pytest
make gen-config  # regenerate all template cookiecutter.json files
```

### Git hook strategy

| Ecosystem                   | Git hooks                                                                     |
| --------------------------- | ----------------------------------------------------------------------------- |
| Root, Python, Go, C++, CUDA | prek with `.pre-commit-config.yaml` (builtin + commitizen + language plugins) |
| TypeScript                  | Husky with commitlint and Vite+ staged checks                                 |
| Rust                        | husky-rs with standalone `.husky` scripts                                     |

### CI and example synchronization

`.github/workflows/ci.yml` validates repository checks, prek hooks, every template variant, Compose files, per-language builds and tests, Docker builds, and container smoke tests. After CI passes on `main`, `.github/workflows/cd.yaml` regenerates the example repositories from the tested commit.

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening an issue or pull request.

## Security

Please report vulnerabilities privately according to [SECURITY.md](SECURITY.md).

## License

This repository is licensed under the MIT License — see [LICENSE.md](LICENSE.md). Generated projects are dual licensed under MIT OR Apache-2.0.

<div align="center">

Maintained by [**@pplmx**](https://github.com/pplmx) · *To infinity and beyond* 🚀

</div>
