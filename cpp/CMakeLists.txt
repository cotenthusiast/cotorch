# Standalone native build. It does not depend on Python, so kernels can be
# tested and benchmarked on their own before any bindings exist.
#
#   cmake -S cpp -B cpp/build
#   cmake --build cpp/build
#   ctest --test-dir cpp/build --output-on-failure
cmake_minimum_required(VERSION 3.20)
project(cotorch_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Default to Release: benchmarking an unoptimised build is meaningless.
# Release defines NDEBUG, which disables assert(), so tests must not rely on it.
# -march=native is deliberately absent: choose SIMD flags yourself when you get there.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(MSVC)
  add_compile_options(/W4)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

add_library(cotorch_matmul STATIC src/matmul.cpp)
set_target_properties(cotorch_matmul PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(cotorch_matmul PUBLIC include)

option(COTORCH_USE_OPENBLAS "Add a matmul kernel that calls OpenBLAS" OFF)
if(COTORCH_USE_OPENBLAS)
  # The suffix covers distros such as Fedora that keep cblas.h in openblas/.
  find_path(OPENBLAS_INCLUDE_DIR cblas.h PATH_SUFFIXES openblas)
  find_library(OPENBLAS_LIBRARY openblas)
  if(NOT OPENBLAS_INCLUDE_DIR OR NOT OPENBLAS_LIBRARY)
    message(FATAL_ERROR
      "COTORCH_USE_OPENBLAS is ON but OpenBLAS was not found "
      "(cblas.h: ${OPENBLAS_INCLUDE_DIR}, library: ${OPENBLAS_LIBRARY}).\n"
      "Install openblas-devel (Fedora) or libopenblas-dev (Ubuntu), or set "
      "CMAKE_PREFIX_PATH to where OpenBLAS is installed.")
  endif()
  target_include_directories(cotorch_matmul PRIVATE ${OPENBLAS_INCLUDE_DIR})
  target_link_libraries(cotorch_matmul PRIVATE ${OPENBLAS_LIBRARY})
  # PUBLIC: kernels.def also builds the Kernel enum in the header and bindings.
  target_compile_definitions(cotorch_matmul PUBLIC COTORCH_USE_OPENBLAS)
endif()

add_library(cotorch_tensor STATIC
  src/tensor.cpp
  src/views.cpp
  src/ops.cpp
  src/reductions.cpp
  src/linalg.cpp
  src/autograd.cpp)
set_target_properties(cotorch_tensor PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(cotorch_tensor PUBLIC include)
target_link_libraries(cotorch_tensor PUBLIC cotorch_matmul)

# Lets `ctest` run the executables registered in tests/.
enable_testing()
add_subdirectory(tests)
