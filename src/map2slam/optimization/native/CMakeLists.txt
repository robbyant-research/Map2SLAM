cmake_minimum_required(VERSION 3.16)
project(map2slam_risam_binding LANGUAGES CXX)

foreach(required
  GTSAM_SOURCE_DIR
  MAP2SLAM_GTSAM_REVISION
  MAP2SLAM_PYTHON_OUTPUT_DIR
  MAP2SLAM_NATIVE_LIB_DIR)
  if(NOT DEFINED ${required})
    message(FATAL_ERROR "${required} must be supplied by build_gtsam_bindings.sh")
  endif()
endforeach()

find_package(Python COMPONENTS Interpreter Development REQUIRED)
set(PYBIND11_FINDPYTHON ON)
set(PYBIND11_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory("${GTSAM_SOURCE_DIR}/wrap/pybind11" pybind11 EXCLUDE_FROM_ALL)

find_package(GTSAM CONFIG REQUIRED)

pybind11_add_module(_map2slam_risam NO_EXTRAS selector.cpp bindings.cpp)
target_compile_features(_map2slam_risam PRIVATE cxx_std_17)
target_compile_definitions(_map2slam_risam PRIVATE
  MAP2SLAM_GTSAM_REVISION="${MAP2SLAM_GTSAM_REVISION}")
target_link_libraries(_map2slam_risam PRIVATE gtsam)

set_target_properties(_map2slam_risam PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${MAP2SLAM_PYTHON_OUTPUT_DIR}"
  BUILD_WITH_INSTALL_RPATH TRUE
  INSTALL_RPATH "${MAP2SLAM_NATIVE_LIB_DIR}")
