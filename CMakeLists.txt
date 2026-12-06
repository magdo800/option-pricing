cmake_minimum_required(VERSION 3.18)
project(option_pricing LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
find_package(Threads REQUIRED)

pybind11_add_module(_mc_cpp cpp/bindings.cpp cpp/mc.cpp)
target_include_directories(_mc_cpp PRIVATE cpp)
target_link_libraries(_mc_cpp PRIVATE Threads::Threads)
target_compile_options(_mc_cpp PRIVATE -O3 -Wall -Wextra)

install(TARGETS _mc_cpp LIBRARY DESTINATION pricing)
