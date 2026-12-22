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
crate_type = {{ cookiecutter.crate_type | tojson }}

for field_name, value in {
    "project_name": project_name,
    "project_slug": project_slug,
    "package_name": package_name,
    "project_desc": project_desc,
    "project_version": project_version,
    "email": email,
    "full_name": full_name,
    "github_username": github_username,
    "crate_type": crate_type,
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
if crate_type not in {"bin", "lib"}:
    fail("crate_type must be either 'bin' or 'lib'")

main_rs = "src/main.rs"
lib_rs = "src/lib.rs"

# Handle crate type and remove unnecessary files
if crate_type == "bin":
    remove_path_if_exists(lib_rs)
else:
    remove_path_if_exists(main_rs)
    remove_path_if_exists("Dockerfile")
    remove_path_if_exists("compose.yml")
    remove_path_if_exists(".dockerignore")
    remove_path_if_exists(".github/workflows/docker.yml")

# Initialize Git repository
try:
    subprocess.run(["git", "init", "-b", "main"], check=True)
except subprocess.CalledProcessError:
    print("Failed to initialize Git repository.")
except FileNotFoundError:
    print("Git not found. Please install Git and try again.")
