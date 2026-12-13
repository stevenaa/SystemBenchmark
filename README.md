# System Benchmark Suite (`sysbench`)

A C++20, x86-64 inline assembly, AVX2/FMA, and CUDA PTX system benchmark suite targeting Linux (Fedora KDE Wayland, AMD Ryzen 24-thread, 64 GiB RAM, NVIDIA RTX 4060 8 GiB VRAM).

## Subsystems Benchmarked

- **CPU (`src/cpu_bench.cpp`)**: Single-thread & multi-thread x86-64 inline assembly integer ILP (`GIOPS`), AVX2 FMA FP32/FP64 (`GFLOPS`), and multi-threaded prime trial division.
- **RAM (`src/ram_bench.cpp`)**: Single-thread & multi-thread AVX2 sequential read, non-temporal write, copy, STREAM triad (`GB/s`), and 256 MiB random pointer-chasing latency (`ns`).
- **SSD (`src/ssd_bench.cpp`)**: `O_DIRECT` (with `buffered+fsync` fallback) 1 MiB sequential read/write (`MB/s`) and random 4K read/write (`IOPS`).
- **GPU (`src/gpu_bench.cpp`)**: Dynamically loaded CUDA Driver API (`libcuda.so.1`) with inline PTX assembly kernels for FP32 FMA (`TFLOPS`), FP64 FMA (`GFLOPS`), and INT32 MAD (`TOPS`).
- **VRAM (`src/vram_bench.cpp`)**: VRAM capacity, PCIe Host-to-Device & Device-to-Host (pinned and pageable `GB/s`), `cuMemcpyDtoD` (`GB/s`), and PTX `vec4` GDDR6 streaming bandwidth (`GB/s`).
- **Display (`src/display_bench.cpp`)**: Wayland `wl_output` / `xdg-shell` (with X11/XRandR and DRM sysfs fallbacks) reported refresh rate (`Hz`), measured VSync frame presentation rate (`Hz`), and avg/P99 frame times (`ms`).
- **Network (`src/net_bench.cpp`)**: Loopback TCP 1-stream & 4-stream throughput (`Gbps`), UDP 1472B throughput (`Gbps`), TCP `TCP_NODELAY` ping-pong RTT (`us`), and WAN TCP connect latency (`ms`).

## Build & Run

```bash
cmake -S . -B build
cmake --build build -j24

# Run all benchmarks
./build/sysbench

# Interactive ncurses TUI
./build/sysbench --tui

# Quick run or JSON output
./build/sysbench --quick
./build/sysbench --quick --json

# Individual subsystems
./build/sysbench --cpu --ram --gpu --vram --ssd --display --net
```
