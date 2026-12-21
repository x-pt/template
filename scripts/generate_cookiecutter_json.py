#!/usr/bin/env python3
"""Generate cookiecutter.json files for each sub-template from a common definition.

This script DRYs the common cookiecutter variables and __prompts__ that are
duplicated across all sub-templates (cuda, cxx, go, py, rs, ts).

Usage:
    uv run python scripts/generate_cookiecutter_json.py

The per-template overrides are defined in the TEMPLATE_CONFIGS dict below.
The script writes cookiecutter.json to each `template/<type>/` directory.
"""

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Repository root
ROOT = Path(__file__).resolve().parent.parent

# JSON indentation width for dict values (like __prompts__)
JSON_INDENT = 4

# Common variables shared by ALL sub-templates
COMMON_VARS: dict[str, Any] = {
    "project_name": "My Awesome Project",
    "project_slug": "{{ cookiecutter.project_name | slugify }}",
    "package_name": "{{ cookiecutter.project_slug | replace('-', '_') }}",
    "project_desc": "A nice project",
    "project_version": "0.0.1",
    "email": "email@example.com",
    "full_name": "Firstname Lastname",
    "github_username": "your-org-or-username",
    # Computed/derived variable
    "__gh_slug": "{{ cookiecutter.github_username }}/{{ cookiecutter.project_slug }}",
}

# Common __prompts__ shared by ALL sub-templates
COMMON_PROMPTS: dict[str, str] = {
    "project_name": "Enter your project name",
    "project_slug": "Generated project identifier (slug)",
    "package_name": "Generated package/module name",
    "project_desc": "Brief project description",
    "project_version": "Initial project version",
    "email": "Author's email address",
    "full_name": "Author's full name",
    "github_username": "GitHub username or organization",
}

# Per-template configurations
# Each entry specifies:
#   - desc: project description (overrides common)
#   - extra_vars: additional cookiecutter variables specific to this template
#   - extra_prompts: additional __prompts__ specific to this template
#   - copy_without_render: list of paths to exclude from rendering (optional)
TEMPLATE_CONFIGS: dict[str, dict[str, Any]] = {
    "cuda": {
        "desc": "A nice cuda project",
        "extra_vars": {
            "cxx_build_tool": ["cmake", "xmake"],
            "cuda_standard_version": "17",
            "cxx_standard_version": "20",
        },
        "extra_prompts": {
            "cxx_build_tool": "Build tool for the CUDA project (cmake or xmake)",
            "cuda_standard_version": "CUDA C++ standard version",
            "cxx_standard_version": "C++ standard version",
        },
    },
    "cxx": {
        "desc": "A nice cxx project",
        "extra_vars": {
            "cxx_build_tool": ["cmake", "xmake"],
            "cxx_standard_version": "20",
        },
        "extra_prompts": {
            "cxx_build_tool": "Build tool for the C++ project (cmake or xmake)",
            "cxx_standard_version": "C++ standard version",
        },
        "copy_without_render": ["third_party"],
    },
    "go": {
        "desc": "A nice go project",
        "extra_vars": {
            "go_version": "1.27",
        },
        "extra_prompts": {
            "go_version": "Go version",
        },
    },
    "py": {
        "desc": "A nice python project",
        "extra_vars": {
            "python_version": "3.14",
        },
        "extra_prompts": {
            "python_version": "Python version",
        },
    },
    "rs": {
        "desc": "A nice rust project",
        "extra_vars": {
            "crate_type": ["bin", "lib"],
        },
        "extra_prompts": {
            "crate_type": "Rust crate type (bin or lib)",
        },
    },
    "ts": {
        "desc": "A nice typescript project",
        "extra_vars": {
            "node_version": "24",
        },
        "extra_prompts": {
            "node_version": "Node.js version",
        },
    },
}


def build_cookiecutter_json(template_name: str) -> dict[str, Any]:
    """Build the cookiecutter.json dict for a given template.

    Key ordering matches the original cookiecutter.json convention:
    1. Common variables (except __gh_slug)
    2. Template-specific variables
    3. __gh_slug (computed)
    4. __prompts__
    5. _copy_without_render (if applicable)
    """
    config = TEMPLATE_CONFIGS[template_name]

    # Separate __gh_slug (computed) from other common vars for ordering
    common_public = {k: v for k, v in COMMON_VARS.items() if k != "__gh_slug"}

    # 1. Common variables (except __gh_slug)
    result: dict[str, Any] = dict(common_public)
    # Override the project_desc for this template
    result["project_desc"] = config["desc"]
    # 2. Template-specific variables
    extra_vars: dict[str, Any] = config.get("extra_vars", {})
    result.update(extra_vars)
    # 3. __gh_slug (computed, placed after template-specific vars)
    result["__gh_slug"] = COMMON_VARS["__gh_slug"]
    # 4. __prompts__: common prompts + any template-specific prompts
    prompts = dict(COMMON_PROMPTS)
    extra_prompts: dict[str, str] = config.get("extra_prompts", {})
    prompts.update(extra_prompts)
    result["__prompts__"] = prompts
    # 5. _copy_without_render (if applicable)
    copy_without_render: list[str] | None = config.get("copy_without_render")
    if copy_without_render is not None:
        result["_copy_without_render"] = copy_without_render

    return result


def format_cookiecutter_json(data: dict[str, Any], template_name: str) -> str:
    """Format cookiecutter.json with blank lines between variable groups.

    Groups:
      1. Common variables (project_name through github_username)
      2. Template-specific variables
      3. __gh_slug (computed)
      4. __prompts__
      5. _copy_without_render (if applicable)
    """
    lines = ["{"]

    config = TEMPLATE_CONFIGS[template_name]
    extra_keys = list(config.get("extra_vars", {}).keys())

    # Build key ordering: common, extra, __gh_slug, __prompts__, _copy_without_render
    all_ordered_keys: list[str] = []
    # Common vars (excluding __gh_slug, which goes later)
    for key in COMMON_VARS:
        if key == "__gh_slug":
            continue
        all_ordered_keys.append(key)
    # Extra vars
    all_ordered_keys.extend(extra_keys)
    # __gh_slug
    all_ordered_keys.append("__gh_slug")
    # __prompts__
    all_ordered_keys.append("__prompts__")
    # _copy_without_render
    if "copy_without_render" in config:
        all_ordered_keys.append("_copy_without_render")

    # Insert blank lines between groups
    group_boundaries = {"__gh_slug", "__prompts__"}
    if extra_keys:
        group_boundaries.add(extra_keys[0])
    if "copy_without_render" in config:
        group_boundaries.add("_copy_without_render")

    for index, key in enumerate(all_ordered_keys):
        if index > 0 and key in group_boundaries:
            lines.append("")
        val = data[key]
        comma = "" if index == len(all_ordered_keys) - 1 else ","
        if isinstance(val, dict):
            # Dict values (like __prompts__) get multi-line pretty formatting
            formatted = json.dumps(val, indent=JSON_INDENT, ensure_ascii=False)
            formatted = formatted.replace("\n", "\n    ")
            lines.append(f'    "{key}": {formatted}{comma}')
        elif isinstance(val, list):
            # List values (like choices) stay on a single line
            lines.append(f'    "{key}": {json.dumps(val, ensure_ascii=False)}{comma}')
        else:
            lines.append(f'    "{key}": {json.dumps(val, ensure_ascii=False)}{comma}')

    lines.append("}")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Generate cookiecutter.json for all sub-templates.

    Exits with an error if any file cannot be written.
    """
    for template_name in TEMPLATE_CONFIGS:
        data = build_cookiecutter_json(template_name)
        content = format_cookiecutter_json(data, template_name)
        out_path = ROOT / "template" / template_name / "cookiecutter.json"
        try:
            out_path.write_text(content, encoding="utf-8")
        except OSError as exc:
            logger.error("Error writing %s: %s", out_path, exc)
            raise SystemExit(1) from exc
        logger.info("Generated %s", out_path)

    logger.info(
        "Generated cookiecutter.json for %d sub-templates.",
        len(TEMPLATE_CONFIGS),
    )
    logger.info("__gh_slug is computed from github_username and project_slug.")
    logger.info("To regenerate, run: uv run python scripts/generate_cookiecutter_json.py")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
