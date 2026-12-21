"""Tests for the cookiecutter.json generator and template configuration integrity."""

import json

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


def test_copy_without_render_only_on_cxx() -> None:
    """Only the C++ template vendors non-rendered third_party headers."""
    assert generator.build_cookiecutter_json("cxx")["_copy_without_render"] == ["third_party"]
    for template_name in sorted(set(generator.TEMPLATE_CONFIGS) - {"cxx"}):
        assert "_copy_without_render" not in generator.build_cookiecutter_json(template_name)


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
