cmake_minimum_required(VERSION 3.20)
project(SystemBenchmark LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/build/bin")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/build/lib")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/build/lib")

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

set(IMGUI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui")

add_executable(sysbench
    src/main.cpp
    src/cpu_bench.cpp
    src/ram_bench.cpp
    src/ssd_bench.cpp
    src/gpu_bench.cpp
    src/vram_bench.cpp
    src/display_bench.cpp
    src/net_bench.cpp
    src/os_bench.cpp
    src/telemetry.cpp
    src/tui.cpp
    src/gui.cpp
    "${IMGUI_DIR}/imgui.cpp"
    "${IMGUI_DIR}/imgui_draw.cpp"
    "${IMGUI_DIR}/imgui_tables.cpp"
    "${IMGUI_DIR}/imgui_widgets.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_glfw.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp"
    ${WAYLAND_GEN_SRCS}
    ${SPV_GEN_SRCS}
)

target_include_directories(sysbench PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${WAYLAND_GEN_DIR}"
    "${IMGUI_DIR}"
    "${IMGUI_DIR}/backends"
)

set_target_properties(sysbench PROPERTIES
    OUTPUT_NAME "$<IF:$<CONFIG:Debug>,sysbench-debug,sysbench>"
)

target_compile_options(sysbench PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-O3 -march=native -Wall -Wextra -Wno-unused-parameter>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:-O0 -g3 -march=native -Wall -Wextra -Wno-unused-parameter>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<OR:$<CONFIG:Release>,$<CONFIG:Debug>>>>:-O2 -march=native -Wall -Wextra -Wno-unused-parameter>
    $<$<AND:$<COMPILE_LANGUAGE:C>,$<CONFIG:Release>>:-O3 -Wall -Wextra>
    $<$<AND:$<COMPILE_LANGUAGE:C>,$<CONFIG:Debug>>:-O0 -g3 -Wall -Wextra>
    $<$<AND:$<COMPILE_LANGUAGE:C>,$<NOT:$<OR:$<CONFIG:Release>,$<CONFIG:Debug>>>>:-O2 -Wall -Wextra>
)

target_compile_definitions(sysbench PRIVATE
    HAVE_WAYLAND_XDG=${HAVE_WAYLAND_XDG}
    HAVE_VK_SPV=${HAVE_VK_SPV}
    SYSBENCH_ICON_PATH="${CMAKE_CURRENT_SOURCE_DIR}/assets/sysbench_icon.png"
)

find_package(Threads REQUIRED)
find_package(glfw3 REQUIRED)
find_package(OpenGL REQUIRED)
find_package(PNG REQUIRED)
target_link_libraries(sysbench PRIVATE
    Threads::Threads
    dl
    glfw
    OpenGL::GL
    PNG::PNG
    wayland-client
    X11
    Xrandr
)
