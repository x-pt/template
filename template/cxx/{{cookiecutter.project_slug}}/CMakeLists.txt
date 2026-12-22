cmake_minimum_required(VERSION 3.22 FATAL_ERROR)

# Project setup with version, description, homepage, and languages.
project(
    {{cookiecutter.project_slug}}
    VERSION {{cookiecutter.__project_version_numeric}}
    DESCRIPTION "{{ cookiecutter.project_desc | replace('\\', '\\\\') | replace('"', '\\"') }}"
    HOMEPAGE_URL "https://github.com/{{cookiecutter.__gh_slug}}"
    LANGUAGES CXX
)

# ===== Project-wide Configuration =====
# Extend CMake module path for custom modules
list(APPEND CMAKE_MODULE_PATH ${CMAKE_SOURCE_DIR}/cmake)

# C++ Standard and Compilation Settings
set(CMAKE_CXX_STANDARD {{cookiecutter.cxx_standard_version}})
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Default build type with configuration
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the type of build" FORCE)
endif()

# Standardized output directories with generator expressions
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/bin>")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/lib>")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/lib>")

# ===== Dependency Management =====
include(FetchContent)

FetchContent_Declare(
    spdlog
    URL "https://github.com/gabime/spdlog/archive/refs/tags/v1.17.0.tar.gz"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(spdlog)

FetchContent_Declare(
    cxxopts
    URL "https://github.com/jarro2783/cxxopts/archive/refs/tags/v3.3.1.tar.gz"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
set(CXXOPTS_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(CXXOPTS_BUILD_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(cxxopts)

set(HTTPLIB_USE_OPENSSL_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_ZLIB_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_BROTLI_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_ZSTD_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_NON_BLOCKING_GETADDRINFO OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    httplib
    URL "https://github.com/yhirose/cpp-httplib/archive/refs/tags/v0.28.0.tar.gz"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(httplib)

# ===== Source File Discovery =====
# Centralized source file discovery with better organization
set(PROJECT_SOURCE_DIRS
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/include
)

# Advanced file discovery with more robust configuration
foreach(DIR ${PROJECT_SOURCE_DIRS})
    file(GLOB_RECURSE CURRENT_HEADERS
        CONFIGURE_DEPENDS
        ${DIR}/*.h
        ${DIR}/*.hpp
        ${DIR}/*.hxx
    )
    file(GLOB_RECURSE CURRENT_SOURCES
        CONFIGURE_DEPENDS
        ${DIR}/*.cpp
        ${DIR}/*.cxx
        ${DIR}/*.cc
    )

    list(APPEND PROJECT_HEADERS ${CURRENT_HEADERS})
    list(APPEND PROJECT_SOURCES ${CURRENT_SOURCES})
endforeach()

# Remove duplicates to prevent potential compilation issues
list(REMOVE_DUPLICATES PROJECT_HEADERS)
list(REMOVE_DUPLICATES PROJECT_SOURCES)
list(FILTER PROJECT_SOURCES EXCLUDE REGEX "/main\\.cpp$")

# ===== Library Target =====
# Create modular library with comprehensive configurations
add_library(${PROJECT_NAME}_lib STATIC
    ${PROJECT_HEADERS}
    ${PROJECT_SOURCES}
)

# Intelligent library linking and include management
target_link_libraries(${PROJECT_NAME}_lib
    PUBLIC
    spdlog::spdlog
    cxxopts::cxxopts
    httplib::httplib
)

# Advanced include directory management
target_include_directories(${PROJECT_NAME}_lib
    PUBLIC
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
)

# ===== Compiler-Specific Optimizations =====
# Robust compiler detection and configuration
if(MSVC)
    target_compile_options(${PROJECT_NAME}_lib PRIVATE
        /W4           # Higher warning level
        /permissive-  # Strict standard conformance
        /utf-8        # UTF-8 source and execution character sets
    )
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(${PROJECT_NAME}_lib PRIVATE
        -Wall         # Enable all warnings
        -Wextra       # Additional warnings
        -Werror       # Treat warnings as errors
        -Wpedantic    # Enforce strict ISO C++ standards
    )
endif()

# ===== Executable Target =====
add_executable(${PROJECT_NAME}
    ${CMAKE_SOURCE_DIR}/src/main.cpp
)

target_link_libraries(${PROJECT_NAME}
    PRIVATE
    ${PROJECT_NAME}_lib
)

# ===== Testing =====
include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
