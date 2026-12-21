-- Specify the project details
set_project("{{cookiecutter.project_slug}}")
set_version("{{cookiecutter.project_version}}")

-- Specify languages
set_languages("cxx{{cookiecutter.cxx_standard_version}}")

-- Add CUDA support
add_requires("cuda", {system = true})

-- Define the target for the library
target("{{cookiecutter.package_name}}_lib")
    set_targetdir("build/lib")
    set_kind("static")
    set_policy("build.cuda.devlink", true)
    add_includedirs("include", {public = true})
    add_files("src/**.cpp|main.cpp", "src/**.cu")
    add_packages("cuda")
    add_links("cudart", "cublas")
    add_cugencodes("sm_75", "sm_80", "sm_86", "sm_89", "sm_90")
    add_cuflags("-std=c++{{cookiecutter.cuda_standard_version}}")

-- Define the target for the executable
target("{{cookiecutter.project_slug}}")
    set_targetdir("build/bin")
    set_kind("binary")
    add_files("src/main.cpp")
    add_deps("{{cookiecutter.package_name}}_lib")

-- Add the tests
includes("tests")
