import os
import shutil
import subprocess


def remove_path_if_exists(path):
    if os.path.exists(path):
        if os.path.isfile(path):
            os.remove(path)
        elif os.path.isdir(path):
            shutil.rmtree(path)


# Get crate type from the cookiecutter template
crate_type = "{{cookiecutter.crate_type}}"

main_rs = "src/main.rs"
lib_rs = "src/lib.rs"

# Handle crate type and remove unnecessary files
if crate_type == "bin":
    remove_path_if_exists(lib_rs)
elif crate_type == "lib":
    remove_path_if_exists(main_rs)
    remove_path_if_exists("Dockerfile")
    remove_path_if_exists("compose.yml")
    remove_path_if_exists(".dockerignore")
else:
    raise ValueError(f"Unknown crate type: {crate_type}")

# Initialize Git repository
try:
    subprocess.run(["git", "init", "-b", "main"], check=True)
except subprocess.CalledProcessError:
    print("Failed to initialize Git repository.")
except FileNotFoundError:
    print("Git not found. Please install Git and try again.")
