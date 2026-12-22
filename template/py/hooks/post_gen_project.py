import keyword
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
python_version = {{ cookiecutter.python_version | tojson }}

for field_name, value in {
    "project_name": project_name,
    "project_slug": project_slug,
    "package_name": package_name,
    "project_desc": project_desc,
    "project_version": project_version,
    "email": email,
    "full_name": full_name,
    "github_username": github_username,
    "python_version": python_version,
}.items():
    if not isinstance(value, str) or not value:
        fail(f"{field_name} must be a non-empty string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        fail(f"{field_name} must not contain control characters or newlines")

if not re.fullmatch(r"[a-z][a-z0-9-]*", project_slug):
    fail("project_slug must start with a lowercase letter and contain only lowercase letters, digits, and hyphens")
if not re.fullmatch(r"[a-z][a-z0-9_]*", package_name):
    fail("package_name must start with a lowercase letter and contain only lowercase letters, digits, and underscores")
if keyword.iskeyword(package_name):
    fail("package_name must not be a Python keyword")
if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?", github_username):
    fail("github_username must be a valid GitHub username or organization")
if not re.fullmatch(r"[^@\s]+@[^@\s]+", email):
    fail("email must be a valid email address")
if not re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?", project_version):
    fail("project_version must be a semantic version such as 0.0.1")
if python_version not in {"3.10", "3.11", "3.12", "3.13", "3.14", "3.15"}:
    fail("python_version must be one of 3.10, 3.11, 3.12, 3.13, 3.14, or 3.15")

pyproject = Path("pyproject.toml")
pyproject_text = pyproject.read_text(encoding="utf-8")
requirement = 'requires-python = ">=3.10"'
if pyproject_text.count(requirement) != 1:
    fail("pyproject.toml is missing the expected requires-python placeholder")
pyproject.write_text(
    pyproject_text.replace(requirement, f'requires-python = ">={python_version}"', 1),
    encoding="utf-8",
)

# Initialize Git repository
try:
    subprocess.run(["git", "init", "-b", "main"], check=True)
except subprocess.CalledProcessError:
    print("Failed to initialize Git repository.")
except FileNotFoundError:
    print("Git not found. Please install Git and try again.")
