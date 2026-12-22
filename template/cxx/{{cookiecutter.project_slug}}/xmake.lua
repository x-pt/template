-- Project Configuration
set_project("{{cookiecutter.project_slug}}")
set_version("{{cookiecutter.project_version}}")
set_languages("c++{{cookiecutter.cxx_standard_version}}")

-- Dependencies
add_requires("spdlog v1.17.0") -- Pin spdlog to match the CMake template
add_requires("cxxopts v3.3.1")
add_requires("cpp-httplib v0.72.0")

-- Define Library Target
target("{{cookiecutter.package_name}}_lib")
    set_kind("static")                               -- Build as a static library
    set_targetdir("build/lib")                       -- Specify output directory
    add_includedirs("include", {public = true})      -- Include project's header files
    add_files("src/*.cpp|main.cpp")                  -- Add project source files, but exclude main.cpp
    add_headerfiles("include/**/*.h")                -- Add project's header files
    add_headerfiles("include/**/*.hpp")              -- Add project's header files
    add_packages("spdlog")                           -- Link spdlog headers and library

-- Define Executable Target
target("{{cookiecutter.project_slug}}")
    set_kind("binary")                -- Build as an executable
    set_targetdir("build/bin")        -- Specify output directory
    add_files("src/main.cpp")         -- Add main source file
    add_deps("{{cookiecutter.package_name}}_lib") -- Link against the library
    add_packages("spdlog", "cxxopts", "cpp-httplib") -- Link third-party packages

-- Tests Configuration
includes("tests")                     -- Include the tests subdirectory
