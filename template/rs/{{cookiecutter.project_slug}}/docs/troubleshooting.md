# Troubleshooting Guide for {{cookiecutter.project_slug}}

## `cargo: command not found`

Install Rust with `rustup` from <https://rustup.rs/> and verify with
`cargo --version`. This template requires Rust 1.100 or newer for the 2024
edition and Cargo lint configuration.

## `make: command not found`

Run the Cargo commands directly, for example:

```bash
cargo build
cargo test
```

## Clippy fails in CI with warnings

Reproduce locally with:

```bash
cargo clippy --all-targets --all-features --workspace -- -D warnings
```

Fix the reported warnings or add a targeted allow attribute with a comment.
