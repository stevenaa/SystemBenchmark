# System Benchmark Suite (`sysbench`)

A C++20, x86-64 inline assembly, AVX2/FMA, CUDA PTX, and Vulkan SPIR-V system benchmark suite with a **Dear ImGui** desktop GUI (default) and an interactive `ncursesw` TUI, targeting Linux (Fedora KDE Wayland, AMD Ryzen 24-thread, 64 GiB RAM, NVIDIA RTX 4060 + AMD Radeon iGPU).

## Subsystems Benchmarked

- **CPU (`src/cpu_bench.cpp`)**: Single-thread & multi-thread x86-64 inline assembly integer ILP (`GIOPS`), AVX2 FMA FP32/FP64 (`GFLOPS`), multi-threaded prime trial division, L1d/L2/L3 cache latency sweep (`ns`), core-to-core atomic latency (`ns`), and SSE4.2 `CRC32C` / `AES-128` (`GB/s`).
- **RAM (`src/ram_bench.cpp`)**: Single-thread & multi-thread AVX2 sequential read, non-temporal write, copy, STREAM triad (`GB/s`), and 256 MiB random pointer-chasing latency comparing `THP (2M)` vs `4K` pages (`ns`).
- **SSD (`src/ssd_bench.cpp`)**: `O_DIRECT` (with `buffered+fsync` fallback) 1 MiB sequential read/write (`MB/s`), random 4K read/write (`IOPS`), and `io_uring` async `QD=32` random 4K (`IOPS`).
- **GPU (`src/gpu_bench.cpp`)**: Dynamically loaded CUDA Driver API (`libcuda.so.1`) with inline PTX assembly kernels (`FP32 FMA`, `FP64 FMA`, `FP16 FMA`, `INT32 MAD`) on NVIDIA, plus Vulkan SPIR-V compute (`shaders/fma_fp32.comp`) across all hardware GPUs (`dGPU` and `iGPU`).
- **VRAM (`src/vram_bench.cpp`)**: CUDA VRAM capacity, PCIe H2D/D2H (pinned & pageable `GB/s`), `cuMemcpyDtoD`, and PTX `vec4` GDDR6 streaming bandwidth on NVIDIA, plus Vulkan device-local capacity & `vkCmdCopyBuffer` `D2D Copy` on non-CUDA GPUs (`iGPU`).
- **Display (`src/display_bench.cpp`)**: Wayland `wl_output` / `xdg-shell` (with X11/XRandR and DRM sysfs fallbacks) reported refresh rate (`Hz`), measured VSync frame presentation rate (`Hz`), and avg/P99 frame times (`ms`).
- **Network (`src/net_bench.cpp`)**: Loopback TCP 1-stream & 4-stream throughput (`Gbps`), UDP 1472B throughput (`Gbps`), TCP `TCP_NODELAY` ping-pong RTT (`us`), and WAN TCP connect latency (`ms`).
- **OS (`src/os_bench.cpp`)**: Raw `SYS_getpid` syscall latency (`ns`), `pipe` context-switch latency (`us`), and `mmap` 4K demand page-fault throughput (`K pg/s`).
- **Sensors (`src/telemetry.cpp`)**: Hardware temperatures, power draw, and clocks via `hwmon`, `intel-rapl`, and dynamically loaded NVML (`libnvidia-ml.so.1`).
- **Equipment IDs (`src/main.cpp`)**: Automatic detection of DMI system/board info, CPU vendor/family/model/stepping, GPU/NVMe PCI IDs, drivers, PCIe link speed/width, NVMe models/firmware/serials, and network interface PCI IDs.

## Dear ImGui Desktop GUI (Default)

Running `./build/bin/sysbench` launches the Dear ImGui (GLFW + OpenGL3) desktop GUI by default:
- **Themes**: `System` (auto-detects KDE/GTK/GNOME dark or light preference), `Dark`, and `Light`.
- **Controls**: `Run Selected` / `Cancel`, per-subsystem `Run` buttons, `Quick` mode, `Live Sensors` (with 60-sample `CPU C` / `GPU C` / `GPU W` sparklines), `Set Base` / `Load Base` / `Clear Base` (`Delta %` column), `Copy MD`, `Export JSON`, metric text filter, `A-` / `A+` font scaling (`11px`–`24px`, `Ctrl+=` / `Ctrl+-`), draggable pane splitters, and `Exit`.
- **Persistence**: Saves theme, font size, Quick mode, Live Sensors, and pane splitter sizes to `~/.config/sysbench/settings.conf`.

## Interactive TUI (`--tui` / `--curses`)

- **Three-pane layout**: `Subsystems`, `Results`, and `Equipment IDs` displayed simultaneously.
- **Color-coded categories & bars**: Distinct color per category, dedicated highlight colors for `iGPU` rows, blank spacers between test groups, and relative `[####....]` scale bars.
- **Controls**:
  - `Tab`: Switch focus between `Subsystems`, `Results`, and `Equipment IDs`
  - `Up` / `Down` (or `j` / `k`): Move cursor in `Subsystems`, or scroll `Results` / `Equipment IDs`
  - `PgUp` / `PgDn` (or `u` / `d`): Scroll `Results` by 5 lines
  - `[` / `]`: Scroll `Equipment IDs`
  - `Space`: Toggle selected subsystem (`a` toggles all/none)
  - `r` / `Enter`: Run selected benchmarks (`s` runs highlighted subsystem only)
  - `m`: Toggle `Quick` / `Full` mode
  - `q`: Quit

## Required Libraries & Build Dependencies

### Core & GUI Libraries
- **Build toolchain**: `cmake >= 3.20`, `make`, C++20 compiler (`g++` or `clang++`), `git`
- **GUI & Windowing**: `glfw3`, `OpenGL` (`libglvnd`), `libpng` (`libpng16`)
- **Display / Wayland / X11**: `wayland-client`, `wayland-protocols` + `wayland-scanner` (for `xdg-shell`), `libX11`, `libXrandr`
- **Vulkan Compute Shader**: `glslc` (`shaderc`) — optional at build time to compile `shaders/fma_fp32.comp`
- **Dear ImGui**: Vendored in `third_party/imgui` (v1.91.8)

### Install Dependencies

**Fedora:**
```bash
sudo dnf install cmake gcc-c++ git glfw-devel libglvnd-devel libpng-devel \
  wayland-devel wayland-protocols-devel libX11-devel libXrandr-devel glslc
```

**Ubuntu / Debian:**
```bash
sudo apt install cmake g++ git libglfw3-dev libgl-dev libpng-dev \
  libwayland-dev wayland-protocols libx11-dev libxrandr-dev glslc
```

> If `third_party/imgui` is missing (e.g. fresh clone without submodules), fetch it once with:
> ```bash
> git clone --depth 1 --branch v1.91.8 https://github.com/ocornut/imgui.git third_party/imgui
> ```

## Build & Run

Quick user-local install (`~/.local/bin/sysbench` + desktop icon):
```bash
./scripts/install.sh          # or ./scripts/install.sh --deps to install system packages first
                              # or ./scripts/install.sh --system for /usr/local
                              # or ./scripts/install.sh --uninstall to remove
```

Or build using `make` (wraps CMake with separated `build/obj/{release,debug}` and `build/bin/`):
```bash
make              # release binary -> build/bin/sysbench
make debug        # debug binary   -> build/bin/sysbench-debug
make test         # build & run tests from tests/
make clean        # rm -rf build/

# Dear ImGui desktop GUI (default)
./build/bin/sysbench

# Interactive ncurses TUI
./build/bin/sysbench --tui

# Run all benchmarks (CLI)
./build/bin/sysbench --cli

# Quick run, JSON output, baseline save/compare, thermal-soak loop, or Equipment IDs
./build/bin/sysbench --cli --quick --save baseline.json
./build/bin/sysbench --cli --quick --compare baseline.json
./build/bin/sysbench --cpu --quick --loop 3
./build/bin/sysbench --ids

# Individual subsystems (CLI)
./build/bin/sysbench --cpu --ram --gpu --vram --ssd --display --net --os --sensors
```

### Desktop Icon Integration (Wayland / KDE / GNOME)

On Wayland, the compositor matches the window `app_id` (`sysbench`) against an installed `.desktop` file and icon:
```bash
mkdir -p ~/.local/share/icons/hicolor/256x256/apps ~/.local/share/applications
cp assets/sysbench_icon.png ~/.local/share/icons/hicolor/256x256/apps/sysbench.png
cp assets/sysbench.desktop ~/.local/share/applications/sysbench.desktop
update-desktop-database ~/.local/share/applications 2>/dev/null || true
```

## Repository Layout

```text
.
├── CMakeLists.txt
├── LICENSE
├── Makefile              # build, debug, test, clean targets
├── include/sysbench/     # Public headers (*.hpp)
├── src/                  # Implementation & entry point (*.cpp)
├── shaders/              # Vulkan compute shaders (fma_fp32.comp)
├── tests/                # Unit & integration tests (test_*.cpp)
├── third_party/imgui/    # Vendored Dear ImGui (v1.91.8)
├── docs/                 # Documentation & notes
├── scripts/install.sh    # User/system install & uninstall helper
├── assets/               # Desktop entry & icon
└── build/                # Gitignored build outputs (obj/{debug,release}, bin, lib, dist)
```

## Runtime Dependencies

CUDA (`libcuda.so.1`), NVML (`libnvidia-ml.so.1`), Vulkan (`libvulkan.so.1`), and `ncursesw` (`libncursesw.so.6`) are loaded dynamically via `dlopen` so the binary stays portable across systems. For the GUI `Load Base` file picker, `kdialog` or `zenity` is used if installed.
