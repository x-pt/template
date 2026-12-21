# Usage Guide for {{cookiecutter.project_slug}}

{% if cookiecutter.crate_type == "bin" -%}

`{{cookiecutter.project_slug}}` is a Rust binary crate.

## Run

```bash
cargo run
```

## Build a release binary

```bash
cargo build --release
./target/release/{{cookiecutter.project_slug}}
```

Place additional modules under `src/` and declare them from `src/main.rs`.

{%- else -%}

`{{cookiecutter.project_slug}}` is a Rust library crate. Its Rust crate name is
`{{cookiecutter.package_name}}`.

## Add as a dependency

```toml
[dependencies]
{{cookiecutter.project_slug}} = "{{cookiecutter.project_version}}"
```

## Use the API

```rust
use {{cookiecutter.package_name}}::add;

assert_eq!(add(2, 2), 4);
```

Add public modules and functions under `src/lib.rs` or additional files in
`src/`.

{%- endif %}
