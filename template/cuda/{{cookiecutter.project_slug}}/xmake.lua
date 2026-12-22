-- Specify the project details
set_project("{{cookiecutter.project_slug}}")
set_version("{{cookiecutter.project_version}}")

-- Add CUDA support
add_requires("cuda", {system = true})

-- Compile CUDA translation units separately so nvcc only receives the CUDA standard.
target("{{cookiecutter.package_name}}_cuda")
    set_targetdir("build/lib")
    set_kind("static")
    set_policy("build.cuda.devlink", true)
    set_languages("cxx{{cookiecutter.cuda_standard_version}}")
    add_includedirs("include", {public = true})
    add_files("src/**.cu")
    add_packages("cuda")
    add_links("cudart", "cublas")
    add_cugencodes("sm_75", "sm_80", "sm_86", "sm_89", "sm_90")

-- Define the target for the C++ library
target("{{cookiecutter.package_name}}_lib")
    set_targetdir("build/lib")
    set_kind("static")
    set_languages("cxx{{cookiecutter.cxx_standard_version}}")
    add_includedirs("include", {public = true})
    add_files("src/**.cpp|main.cpp")
    add_deps("{{cookiecutter.package_name}}_cuda")
    add_packages("cuda")

-- Define the target for the executable
target("{{cookiecutter.project_slug}}")
    set_targetdir("build/bin")
    set_kind("binary")
    set_languages("cxx{{cookiecutter.cxx_standard_version}}")
    add_files("src/main.cpp")
    add_deps("{{cookiecutter.package_name}}_lib")
    add_packages("cuda")

-- Add the tests
includes("tests")
