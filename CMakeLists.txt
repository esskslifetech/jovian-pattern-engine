cmake_minimum_required(VERSION 3.20)
project(jovian_pattern_engine VERSION 1.0.0 LANGUAGES CXX)

# ============================================================================
# Top-level CMake for Jovian Pattern Engine
# Builds the C++ DSP core and the pybind11 Python module.
# ============================================================================

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Options
option(JPE_BUILD_TESTS "Build C++ tests" OFF)
option(JPE_BUILD_PYBIND "Build Python bindings (pybind11)" ON)

# Top-level
add_subdirectory(cpp)

if(JPE_BUILD_TESTS)
    enable_testing()
    add_subdirectory(cpp/tests)
endif()
