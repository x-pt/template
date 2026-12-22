import re
import subprocess
import sys
from pathlib import Path


def fail(message):
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


project_name = {{ cookiecutter.project_name | tojson }}
project_slug = {{ cookiecutter.project_slug | tojson }}
package_name = {{ cookiecutter.package_name | tojson }}
project_desc = {{ cookiecutter.project_desc | tojson }}
project_version = {{ cookiecutter.project_version | tojson }}
email = {{ cookiecutter.email | tojson }}
full_name = {{ cookiecutter.full_name | tojson }}
github_username = {{ cookiecutter.github_username | tojson }}
go_version = {{ cookiecutter.go_version | tojson }}

for field_name, value in {
    "project_name": project_name,
    "project_slug": project_slug,
    "package_name": package_name,
    "project_desc": project_desc,
    "project_version": project_version,
    "email": email,
    "full_name": full_name,
    "github_username": github_username,
    "go_version": go_version,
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
if go_version not in {"1.23", "1.24", "1.25", "1.26", "1.27"}:
    fail("go_version must be one of 1.23, 1.24, 1.25, 1.26, or 1.27")

go_mod = Path("go.mod")
go_mod_text = go_mod.read_text(encoding="utf-8")
module_line = "module example.com/example"
go_line = "go 1.23"
if go_mod_text.count(module_line) != 1 or go_mod_text.count(go_line) != 1:
    fail("go.mod is missing the expected module or go version placeholder")
go_mod.write_text(
    go_mod_text.replace(module_line, f"module github.com/{github_username}/{project_slug}", 1).replace(
        go_line, f"go {go_version}", 1
    ),
    encoding="utf-8",
)

# Initialize Git repository
try:
    subprocess.run(["git", "init", "-b", "main"], check=True)
except subprocess.CalledProcessError:
    print("Failed to initialize Git repository.")
except FileNotFoundError:
    print("Git not found. Please install Git and try again.")
