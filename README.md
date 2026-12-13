# System Benchmark Suite (`sysbench`)

A C++20, x86-64 inline assembly, AVX2/FMA, CUDA PTX, and Vulkan SPIR-V system benchmark suite with an interactive `ncursesw` TUI, targeting Linux (Fedora KDE Wayland, AMD Ryzen 24-thread, 64 GiB RAM, NVIDIA RTX 4060 + AMD Radeon iGPU).

## Subsystems Benchmarked

- **CPU (`src/cpu_bench.cpp`)**: Single-thread & multi-thread x86-64 inline assembly integer ILP (`GIOPS`), AVX2 FMA FP32/FP64 (`GFLOPS`), and multi-threaded prime trial division.
- **RAM (`src/ram_bench.cpp`)**: Single-thread & multi-thread AVX2 sequential read, non-temporal write, copy, STREAM triad (`GB/s`), and 256 MiB random pointer-chasing latency (`ns`).
- **SSD (`src/ssd_bench.cpp`)**: `O_DIRECT` (with `buffered+fsync` fallback) 1 MiB sequential read/write (`MB/s`) and random 4K read/write (`IOPS`).
- **GPU (`src/gpu_bench.cpp`)**: Dynamically loaded CUDA Driver API (`libcuda.so.1`) with inline PTX assembly kernels (`FP32 FMA`, `FP64 FMA`, `INT32 MAD`) on NVIDIA, plus Vulkan SPIR-V compute (`shaders/fma_fp32.comp`) across all hardware GPUs (`dGPU` and `iGPU`).
- **VRAM (`src/vram_bench.cpp`)**: CUDA VRAM capacity, PCIe H2D/D2H (pinned & pageable `GB/s`), `cuMemcpyDtoD`, and PTX `vec4` GDDR6 streaming bandwidth on NVIDIA, plus Vulkan device-local capacity & `vkCmdCopyBuffer` `D2D Copy` on non-CUDA GPUs (`iGPU`).
- **Display (`src/display_bench.cpp`)**: Wayland `wl_output` / `xdg-shell` (with X11/XRandR and DRM sysfs fallbacks) reported refresh rate (`Hz`), measured VSync frame presentation rate (`Hz`), and avg/P99 frame times (`ms`).
- **Network (`src/net_bench.cpp`)**: Loopback TCP 1-stream & 4-stream throughput (`Gbps`), UDP 1472B throughput (`Gbps`), TCP `TCP_NODELAY` ping-pong RTT (`us`), and WAN TCP connect latency (`ms`).
- **Equipment IDs (`src/main.cpp`)**: Automatic detection of DMI system/board info, CPU vendor/family/model/stepping, GPU PCI IDs & drivers, NVMe controllers/models/firmware/serials, and network interface PCI IDs.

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

## Build & Run

```bash
cmake -S . -B build
cmake --build build -j24

# Interactive ncurses TUI
./build/sysbench --tui

# Run all benchmarks (CLI)
./build/sysbench

# Quick run, JSON output, or Equipment IDs only
./build/sysbench --quick
./build/sysbench --quick --json
./build/sysbench --ids

# Individual subsystems
./build/sysbench --cpu --ram --gpu --vram --ssd --display --net
```

## Runtime Dependencies

CUDA (`libcuda.so.1`), Vulkan (`libvulkan.so.1`), and `ncursesw` (`libncursesw.so.6`) are loaded dynamically via `dlopen` so the binary stays portable across Fedora and container runtimes.
