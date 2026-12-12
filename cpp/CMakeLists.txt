cmake_minimum_required(VERSION 3.20)
project(echo_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(echo_headers INTERFACE)
target_include_directories(echo_headers INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

set(ECHO_STRICT_FLAGS
    -O2
    -fno-exceptions
    -fno-rtti
    -ffp-contract=off
    -Wall
    -Wextra
    -Werror
)

# Native freestanding C++20 unit test binary (no exceptions, no RTTI)
add_executable(test_echo_cpp tests/test_echo_cpp.cpp)
target_link_libraries(test_echo_cpp PRIVATE echo_headers)
target_compile_options(test_echo_cpp PRIVATE ${ECHO_STRICT_FLAGS})

# Host-only C ABI shared library for Python ctypes parity verification
add_library(echo_c_api SHARED c_api/echo_c_api.cpp)
target_link_libraries(echo_c_api PRIVATE echo_headers)
target_compile_options(echo_c_api PRIVATE ${ECHO_STRICT_FLAGS})
set_target_properties(echo_c_api PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
)

# Host compile of the bare-metal MCU unit (object only): keeps its reader/writer stubs in
# step with the storage concepts on every build, not only under arm-none-eabi-g++.
add_library(echo_mcu_compile_check OBJECT tests/mcu_compile_check.cpp)
target_link_libraries(echo_mcu_compile_check PRIVATE echo_headers)
target_compile_options(echo_mcu_compile_check PRIVATE ${ECHO_STRICT_FLAGS})
target_compile_definitions(echo_mcu_compile_check PRIVATE ECHO_MCU_D=4)

enable_testing()
add_test(NAME test_echo_cpp COMMAND test_echo_cpp)
