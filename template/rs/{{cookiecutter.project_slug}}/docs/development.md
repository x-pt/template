# Development Guide for {{cookiecutter.project_slug}}

Welcome to the development guide for `{{cookiecutter.project_slug}}`!
This document will walk you through setting up your development environment, running tests, building the project, and maintaining code quality.

## Table of Contents

- [Setting Up the Development Environment](#setting-up-the-development-environment)
    - [Prerequisites](#prerequisites)
- [Running Tests](#running-tests)
- [Building the Project](#building-the-project)
- [Code Style and Linting](#code-style-and-linting)
- [Generating Documentation](#generating-documentation)

## Setting Up the Development Environment

### Prerequisites

- Rust 1.100+ with `rustfmt` and `clippy` components
- GNU Make (optional; Cargo commands can be run directly)

1. **Clone the Repository**: Start by cloning the project repository to your local machine and navigate to the project directory:

    ```bash
    git clone https://github.com/{{cookiecutter.__gh_slug}}.git
    cd {{cookiecutter.project_slug}}
    ```

2. **Build the Project**: This command compiles the project and its dependencies:

    ```bash
    make build
    ```

3. **Install Git Hooks** (optional): Git hooks are managed with `husky-rs`
   and installed automatically when running `cargo test`. To install them
   without running tests:

    ```bash
    make init
    ```

## Running Tests

Tests are crucial to ensure the stability of the project. To run all tests, use the following command:

```bash
make test
```

This command will compile the code and run all tests, ensuring all components work as expected.

Add unit tests next to the code with `#[cfg(test)]` modules, and integration tests under `tests/`.

## Building the Project

To build the project in release mode, use:

```bash
make build
```

This command compiles the crate in release mode. Binary crates produce an executable under `target/release/`; library crates produce compiled artifacts there as well.

## Code Style and Linting

Maintaining consistent code style is essential. We use `rustfmt` for formatting and `clippy` for linting.

To format your code, run:

```bash
make fmt
```

To run the linter:

```bash
make clippy
```

These commands will automatically check and optionally fix any code style issues according to the project's style guide.

## Generating Documentation

To generate the project documentation, run:

```bash
make doc
```

This generates documentation for the project's public API without building
dependency documentation.

## Cleaning Up

To clean up build artifacts and other generated files, you can use:

```bash
make clean
```

This will remove the `target` directory{% if cookiecutter.crate_type == "bin" %} and clean up any Docker-related resources{% endif %}.
