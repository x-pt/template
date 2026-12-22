import os
import re
import shutil
import subprocess
import sys


def fail(message):
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def remove_path_if_exists(path):
    if os.path.exists(path):
        if os.path.isfile(path):
            os.remove(path)
        elif os.path.isdir(path):
            shutil.rmtree(path)


project_name = {{ cookiecutter.project_name | tojson }}
project_slug = {{ cookiecutter.project_slug | tojson }}
package_name = {{ cookiecutter.package_name | tojson }}
project_desc = {{ cookiecutter.project_desc | tojson }}
project_version = {{ cookiecutter.project_version | tojson }}
email = {{ cookiecutter.email | tojson }}
full_name = {{ cookiecutter.full_name | tojson }}
github_username = {{ cookiecutter.github_username | tojson }}
cxx_build_tool = {{ cookiecutter.cxx_build_tool | tojson }}
cxx_standard_version = {{ cookiecutter.cxx_standard_version | tojson }}
cuda_standard_version = {{ cookiecutter.cuda_standard_version | tojson }}

for field_name, value in {
    "project_name": project_name,
    "project_slug": project_slug,
    "package_name": package_name,
    "project_desc": project_desc,
    "project_version": project_version,
    "email": email,
    "full_name": full_name,
    "github_username": github_username,
    "cxx_build_tool": cxx_build_tool,
    "cxx_standard_version": cxx_standard_version,
    "cuda_standard_version": cuda_standard_version,
}.items():
    if not isinstance(value, str) or not value:
        fail(f"{field_name} must be a non-empty string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        fail(f"{field_name} must not contain control characters or newlines")

if not re.fullmatch(r"[a-z][a-z0-9-]*", project_slug):
    fail("project_slug must start with a lowercase letter and contain only lowercase letters, digits, and hyphens")
if not re.fullmatch(r"[a-z][a-z0-9_]*", package_name):
    fail("package_name must start with a lowercase letter and contain only lowercase letters, digits, and underscores")
if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?", github_username):
    fail("github_username must be a valid GitHub username or organization")
if not re.fullmatch(r"[^@\s]+@[^@\s]+", email):
    fail("email must be a valid email address")
if not re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?", project_version):
    fail("project_version must be a semantic version such as 0.0.1")
if cxx_build_tool not in {"cmake", "xmake"}:
    fail("cxx_build_tool must be either 'cmake' or 'xmake'")
if cxx_standard_version not in {"11", "14", "17", "20", "23", "26"}:
    fail("cxx_standard_version must be one of 11, 14, 17, 20, 23, 26")
if cuda_standard_version not in {"11", "14", "17", "20"}:
    fail("cuda_standard_version must be one of 11, 14, 17, 20")

cmake_root = "CMakeLists.txt"
cmake_test = "tests/CMakeLists.txt"
cmake_presets = "CMakePresets.json"
cmake_custom = "cmake"
xmake_root = "xmake.lua"
xmake_test = "tests/xmake.lua"

if cxx_build_tool == "cmake":
    remove_path_if_exists(xmake_root)
    remove_path_if_exists(xmake_test)
else:
    remove_path_if_exists(cmake_root)
    remove_path_if_exists(cmake_test)
    remove_path_if_exists(cmake_presets)
    remove_path_if_exists(cmake_custom)

# Initialize Git repository
try:
    subprocess.run(["git", "init", "-b", "main"], check=True)
except subprocess.CalledProcessError:
    print("Failed to initialize Git repository.")
except FileNotFoundError:
    print("Git not found. Please install Git and try again.")
