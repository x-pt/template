"""Tests for the cookiecutter.json generator and template configuration integrity."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import tomli as tomllib
import yaml

from scripts import generate_cookiecutter_json as generator


def test_templates_match_configuration() -> None:
    """Every configured template must exist on disk, and vice versa."""
    template_dirs = sorted(
        path.name
        for path in (generator.ROOT / "template").iterdir()
        if path.is_dir() and (path / "cookiecutter.json").is_file()
    )
    assert sorted(generator.TEMPLATE_CONFIGS) == template_dirs


def test_generated_cookiecutter_json_is_in_sync() -> None:
    """Committed cookiecutter.json files must match the generator output."""
    for template_name in sorted(generator.TEMPLATE_CONFIGS):
        expected = generator.format_cookiecutter_json(
            generator.build_cookiecutter_json(template_name),
            template_name,
        )
        path = generator.ROOT / "template" / template_name / "cookiecutter.json"
        actual = path.read_text(encoding="utf-8")
        assert actual == expected, f"{path} is out of sync; run `make gen-config`"


def test_generated_cookiecutter_json_is_valid_and_has_prompts() -> None:
    """Generated files must be valid JSON and describe every user-facing variable."""
    for template_name in sorted(generator.TEMPLATE_CONFIGS):
        data = generator.build_cookiecutter_json(template_name)
        config = generator.TEMPLATE_CONFIGS[template_name]

        parsed = json.loads(generator.format_cookiecutter_json(data, template_name))
        assert parsed == data

        prompts = data["__prompts__"]
        for variable in generator.COMMON_VARS:
            if variable.startswith("__"):
                continue
            assert variable in prompts
        for variable in config.get("extra_vars", {}):
            assert variable in data
            assert variable in prompts
        assert "__gh_slug" in data
        assert "__gh_slug_lower" in data
        assert "__project_version_numeric" in data


def test_copy_without_render_only_on_cxx() -> None:
    """Only the C++ template vendors non-rendered third_party headers."""
    assert generator.build_cookiecutter_json("cxx")["_copy_without_render"] == ["third_party"]
    for template_name in sorted(set(generator.TEMPLATE_CONFIGS) - {"cxx"}):
        assert "_copy_without_render" not in generator.build_cookiecutter_json(template_name)


def test_template_manifests_are_parseable_before_rendering() -> None:
    """Unrendered template manifests must remain parseable by dependency graph tooling."""
    template_root = generator.ROOT / "template"

    pyproject_path = template_root / "py" / "{{cookiecutter.project_slug}}" / "pyproject.toml"
    pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    assert pyproject["project"]["name"] == "{{cookiecutter.project_slug}}"
    assert pyproject["project"]["requires-python"] == ">=3.10"

    package_path = template_root / "ts" / "{{cookiecutter.project_slug}}" / "package.json"
    package = json.loads(package_path.read_text(encoding="utf-8"))
    assert package["name"] == "{{cookiecutter.project_slug}}"
    assert package["engines"]["node"] == ">=20"

    cargo_path = template_root / "rs" / "{{cookiecutter.project_slug}}" / "Cargo.toml"
    cargo = tomllib.loads(cargo_path.read_text(encoding="utf-8"))
    assert cargo["package"]["name"] == "{{cookiecutter.project_slug}}"

    go_mod = (template_root / "go" / "{{cookiecutter.project_slug}}" / "go.mod").read_text(encoding="utf-8")
    assert "module example.com/example\n" in go_mod
    assert "\ngo 1.23\n" in go_mod
    assert "{{" not in go_mod


def test_workflows_pin_actions_to_commit_shas() -> None:
    """Every external GitHub Action reference must be pinned to a full commit SHA."""
    workflows = list((generator.ROOT / ".github" / "workflows").glob("*.yml"))
    workflows += list((generator.ROOT / ".github" / "workflows").glob("*.yaml"))
    for template_dir in (generator.ROOT / "template").iterdir():
        workflow_dir = template_dir / "{{cookiecutter.project_slug}}" / ".github" / "workflows"
        if workflow_dir.is_dir():
            workflows.extend(workflow_dir.glob("*.yml"))
    for workflow in workflows:
        for line_number, line in enumerate(workflow.read_text(encoding="utf-8").splitlines(), 1):
            assert '>> ""' not in line, f"{workflow}:{line_number} writes to an empty path"
            match = re.search(r"\buses:\s*([^\s@]+)@(\S+)", line)
            if match:
                assert re.fullmatch(r"[0-9a-f]{40}", match.group(2)), (
                    f"{workflow}:{line_number} must pin {match.group(1)} to a 40-char commit SHA"
                )


def test_pre_commit_hooks_pin_revisions() -> None:
    """Every pre-commit hook must be pinned to a full commit SHA."""
    configs = [generator.ROOT / ".pre-commit-config.yaml"]
    for template_dir in (generator.ROOT / "template").iterdir():
        config = template_dir / "{{cookiecutter.project_slug}}" / ".pre-commit-config.yaml"
        if config.is_file():
            configs.append(config)
    for config in configs:
        parsed = yaml.safe_load(config.read_text(encoding="utf-8"))
        for repo in parsed["repos"]:
            assert re.fullmatch(r"[0-9a-f]{40}", repo["rev"]), (
                f"{config}: {repo['repo']} revision must be a 40-char commit SHA"
            )


def test_extra_vars_have_expected_defaults() -> None:
    """Template-specific defaults remain stable and machine-readable."""
    values = {name: generator.build_cookiecutter_json(name)["project_desc"] for name in generator.TEMPLATE_CONFIGS}
    for value in values.values():
        assert value.startswith("A nice ")

    assert generator.build_cookiecutter_json("go")["go_version"] == "1.27"
    assert generator.build_cookiecutter_json("py")["python_version"] == "3.14"
    assert generator.build_cookiecutter_json("ts")["node_version"] == "24"
    assert generator.build_cookiecutter_json("rs")["crate_type"] == ["bin", "lib"]
    assert generator.build_cookiecutter_json("cxx")["cxx_build_tool"] == ["cmake", "xmake"]
    assert generator.build_cookiecutter_json("cuda")["cxx_build_tool"] == ["cmake", "xmake"]


def _cookiecutter_executable() -> Path:
    executable = Path(sys.executable).with_name("cookiecutter")
    assert executable.exists(), f"cookiecutter executable not found at {executable}"
    return executable


def _run_cookiecutter(
    template: str,
    context: dict[str, str],
    output_dir: Path,
    extra_args: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    config_path = output_dir / "context.yml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump({"default_context": context}), encoding="utf-8")
    env = os.environ.copy()
    env["HUSKY"] = "0"
    return subprocess.run(
        [
            str(_cookiecutter_executable()),
            "--no-input",
            "--config-file",
            str(config_path),
            "-o",
            str(output_dir / template),
            str(generator.ROOT / "template" / template),
            *(extra_args or []),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_special_characters_generate_valid_projects(tmp_path: Path) -> None:
    """Quotes, colons, pre-release versions, and uppercase owners render valid files."""
    context = {
        "project_name": 'My: "Special" Project',
        "project_slug": "special-test",
        "package_name": "special_test",
        "project_desc": 'A "quoted" description: with colon #hash and \\ slash',
        "project_version": "1.2.3-alpha.1",
        "email": "author@example.com",
        "full_name": 'Ada "The Count" Lovelace',
        "github_username": "X-Pt-Org",
    }
    for template in ("py", "ts", "rs", "go", "cxx", "cuda"):
        result = _run_cookiecutter(template, context, tmp_path)
        assert result.returncode == 0, f"{template}: {result.stdout}\n{result.stderr}"
        project = tmp_path / template / "special-test"
        assert (project / ".git" / "HEAD").read_text(encoding="utf-8").strip() == "ref: refs/heads/main"

        for json_file in project.rglob("*.json"):
            json.loads(json_file.read_text(encoding="utf-8"))
        for toml_file in project.rglob("*.toml"):
            tomllib.loads(toml_file.read_text(encoding="utf-8"))
        for pattern in ("*.yml", "*.yaml"):
            for yaml_file in project.rglob(pattern):
                list(yaml.safe_load_all(yaml_file.read_text(encoding="utf-8")))

        if template == "py":
            pyproject = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
            assert pyproject["project"]["description"] == context["project_desc"]
            assert pyproject["project"]["authors"][0]["name"] == context["full_name"]
            assert pyproject["project"]["requires-python"] == ">=3.14"
        if template == "ts":
            package = json.loads((project / "package.json").read_text(encoding="utf-8"))
            assert package["description"] == context["project_desc"]
            assert package["author"] == context["full_name"]
            assert package["engines"]["node"] == ">=24"
        if template == "rs":
            cargo = tomllib.loads((project / "Cargo.toml").read_text(encoding="utf-8"))
            assert cargo["package"]["description"] == context["project_desc"]
            assert cargo["package"]["authors"] == [f"{context['full_name']} <{context['email']}>"]
        if template == "go":
            go_mod = (project / "go.mod").read_text(encoding="utf-8")
            assert go_mod.startswith("module github.com/X-Pt-Org/special-test\n")
            assert "\ngo 1.27\n" in go_mod

        docker = (project / ".github" / "workflows" / "docker.yml").read_text(encoding="utf-8")
        assert "ghcr.io/x-pt-org/special-test" in docker
        release = yaml.safe_load((project / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8"))
        assert release["name"].endswith(" Release")
        if template in {"cxx", "cuda"}:
            cmake = (project / "CMakeLists.txt").read_text(encoding="utf-8")
            assert "VERSION 1.2.3" in cmake
            assert 'DESCRIPTION "A \\"quoted\\" description: with colon #hash and \\\\ slash"' in cmake


def test_cmake_fetch_content_pins_url_hashes() -> None:
    """CMake-fetched dependencies must verify archive checksums."""
    for template in ("cxx", "cuda"):
        for relative in ("CMakeLists.txt", "tests/CMakeLists.txt"):
            path = generator.ROOT / "template" / template / "{{cookiecutter.project_slug}}" / relative
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            for block in re.findall(r"FetchContent_Declare\((.*?)\)", text, re.S):
                if re.search(r"\bURL\s", block):
                    assert re.search(r"URL_HASH\s+SHA256=[0-9a-f]{64}", block), (
                        f"{path} has a FetchContent URL without a SHA256 hash"
                    )


def test_default_dockerfiles_pin_base_images(tmp_path: Path) -> None:
    """Rendered Dockerfiles pin every external base image by digest."""
    cases = [(template, []) for template in ("py", "ts", "rs", "go", "cxx", "cuda")]
    cases += [
        ("cxx", ["cxx_build_tool=xmake"]),
        ("cuda", ["cxx_build_tool=xmake"]),
        ("py", ["python_version=3.13"]),
        ("go", ["go_version=1.26"]),
        ("ts", ["node_version=22"]),
    ]
    context = {"project_name": "Demo Project", "project_slug": "demo-project", "package_name": "demo_project"}
    for template, extra_args in cases:
        suffix = "-".join(extra_args) or "default"
        output_dir = tmp_path / f"{template}-{suffix}"
        result = _run_cookiecutter(template, context, output_dir, extra_args=extra_args)
        assert result.returncode == 0, f"{template}: {result.stdout}\n{result.stderr}"
        dockerfile = (output_dir / template / "demo-project" / "Dockerfile").read_text(encoding="utf-8")
        for line in dockerfile.splitlines():
            stripped = line.strip()
            if not stripped.startswith("FROM "):
                continue
            image = stripped.split()[1]
            if image in {"builder", "validator", "uv"}:
                continue
            assert "@sha256:" in image, f"{template} {suffix}: unpinned base image {image}"


def test_invalid_context_is_rejected(tmp_path: Path) -> None:
    """Invalid template options fail cleanly without leaving a generated project."""
    config_cases = [
        ("py", {"python_version": "3.9"}),
        ("py", {"python_version": "3.99"}),
        ("go", {"go_version": "1.22"}),
        ("go", {"go_version": "1.99"}),
        ("ts", {"node_version": "18"}),
        ("ts", {"node_version": "21"}),
        ("ts", {"node_version": "999"}),
        ("py", {"package_name": "class"}),
        ("py", {"package_name": "123_pkg"}),
        ("rs", {"project_slug": "123"}),
    ]
    cli_cases = [
        ("cxx", ["cxx_build_tool=make"]),
        ("rs", ['crate_type=bin"; __import__("os").system("true") #']),
    ]
    for template, override in config_cases:
        output_dir = tmp_path / template
        result = _run_cookiecutter(template, override, output_dir)
        assert result.returncode != 0, f"{template} unexpectedly accepted {override}"
        generated_root = output_dir / template
        assert not generated_root.exists() or not any(generated_root.iterdir())
    for template, extra_args in cli_cases:
        output_dir = tmp_path / f"{template}-cli"
        result = _run_cookiecutter(template, {}, output_dir, extra_args=extra_args)
        assert result.returncode != 0, f"{template} unexpectedly accepted {extra_args}"
        generated_root = output_dir / template
        assert not generated_root.exists() or not any(generated_root.iterdir())
