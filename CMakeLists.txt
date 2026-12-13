cmake_minimum_required(VERSION 3.20)
project(SystemBenchmark LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Generate xdg-shell Wayland protocol client header/code if wayland-scanner is available
find_program(WAYLAND_SCANNER wayland-scanner)
set(XDG_SHELL_XML "/usr/share/wayland-protocols/stable/xdg-shell/xdg-shell.xml")

set(WAYLAND_GEN_DIR "${CMAKE_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${WAYLAND_GEN_DIR}")

find_program(GLSLC_EXEC glslc)
if(GLSLC_EXEC)
    add_custom_command(
        OUTPUT "${WAYLAND_GEN_DIR}/fma_fp32_spv.inc"
        COMMAND "${GLSLC_EXEC}" -fshader-stage=compute -O -mfmt=c
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/fma_fp32.comp"
                -o "${WAYLAND_GEN_DIR}/fma_fp32_spv.inc"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/fma_fp32.comp"
        COMMENT "Compiling fma_fp32.comp to SPIR-V"
    )
    set(HAVE_VK_SPV 1)
    set(SPV_GEN_SRCS "${WAYLAND_GEN_DIR}/fma_fp32_spv.inc")
else()
    set(HAVE_VK_SPV 0)
    set(SPV_GEN_SRCS "")
endif()

if(WAYLAND_SCANNER AND EXISTS "${XDG_SHELL_XML}")
    add_custom_command(
        OUTPUT "${WAYLAND_GEN_DIR}/xdg-shell-client-protocol.h"
        COMMAND "${WAYLAND_SCANNER}" client-header "${XDG_SHELL_XML}" "${WAYLAND_GEN_DIR}/xdg-shell-client-protocol.h"
        DEPENDS "${XDG_SHELL_XML}"
        COMMENT "Generating xdg-shell-client-protocol.h"
    )
    add_custom_command(
        OUTPUT "${WAYLAND_GEN_DIR}/xdg-shell-protocol.c"
        COMMAND "${WAYLAND_SCANNER}" private-code "${XDG_SHELL_XML}" "${WAYLAND_GEN_DIR}/xdg-shell-protocol.c"
        DEPENDS "${XDG_SHELL_XML}"
        COMMENT "Generating xdg-shell-protocol.c"
    )
    set(HAVE_WAYLAND_XDG 1)
    set(WAYLAND_GEN_SRCS
        "${WAYLAND_GEN_DIR}/xdg-shell-client-protocol.h"
        "${WAYLAND_GEN_DIR}/xdg-shell-protocol.c"
    )
else()
    set(HAVE_WAYLAND_XDG 0)
    set(WAYLAND_GEN_SRCS "")
endif()

add_executable(sysbench
    src/main.cpp
    src/cpu_bench.cpp
    src/ram_bench.cpp
    src/ssd_bench.cpp
    src/gpu_bench.cpp
    src/vram_bench.cpp
    src/display_bench.cpp
    src/net_bench.cpp
    src/tui.cpp
    ${WAYLAND_GEN_SRCS}
    ${SPV_GEN_SRCS}
)

target_include_directories(sysbench PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${WAYLAND_GEN_DIR}"
)

target_compile_options(sysbench PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:C>:-O3 -Wall -Wextra>
)

target_compile_definitions(sysbench PRIVATE
    HAVE_WAYLAND_XDG=${HAVE_WAYLAND_XDG}
    HAVE_VK_SPV=${HAVE_VK_SPV}
)

find_package(Threads REQUIRED)
target_link_libraries(sysbench PRIVATE
    Threads::Threads
    dl
    wayland-client
    X11
    Xrandr
)
