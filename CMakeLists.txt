cmake_minimum_required(VERSION 3.15...3.30)
project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)
find_package(Threads REQUIRED)

pybind11_add_module(_core MODULE src/clusterdc/_core.cpp)
target_link_libraries(_core PRIVATE Threads::Threads)

# The C++ kernels must give bit-identical geometry decisions to the NumPy
# fallback, so floating-point contraction (FMA fusion) is disabled.
if(MSVC)
  target_compile_options(_core PRIVATE /O2 /fp:precise /W3)
else()
  target_compile_options(_core PRIVATE -O3 -ffp-contract=off -Wall -Wextra)
endif()

install(TARGETS _core LIBRARY DESTINATION clusterdc)
