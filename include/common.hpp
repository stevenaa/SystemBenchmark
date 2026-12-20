#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace sysbench {

using Clock = std::chrono::steady_clock;

inline double elapsed_sec(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

// Inline x86-64 RDTSCP cycle counter
inline uint64_t rdtscp(uint32_t* aux = nullptr) {
#if defined(__x86_64__) || defined(_M_X64)
    uint32_t lo, hi, c;
    asm volatile("rdtscp" : "=a"(lo), "=d"(hi), "=c"(c));
    if (aux) *aux = c;
    return (static_cast<uint64_t>(hi) << 32) | lo;
#else
    if (aux) *aux = 0;
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now().time_since_epoch())
            .count());
#endif
}

struct BenchOptions {
    bool run_cpu = false;
    bool run_ram = false;
    bool run_ssd = false;
    bool run_gpu = false;
    bool run_vram = false;
    bool run_display = false;
    bool run_net = false;
    bool run_os = false;
    bool run_sensors = false;
    bool quick = false;
    bool json = false;
    bool tui = false;
    bool gui = false;
    int threads = 0; // 0 = auto (hardware_concurrency)
    int loop_count = 1;
    std::string ssd_path = "";
    std::string net_host = "127.0.0.1";
    uint16_t net_port = 19876;
    bool net_server = false;
    std::string save_path = "";
    std::string compare_path = "";
};

struct Metric {
    std::string category;
    std::string name;
    double value;
    std::string unit;
    std::string note;
};

struct EquipmentId {
    std::string kind;
    std::string name;
    std::string id;
};

struct SystemInfo {
    std::string os_name;
    std::string kernel;
    std::string cpu_model;
    int logical_cpus = 0;
    double total_ram_gb = 0.0;
    std::string gpu_name;
    double vram_total_gb = 0.0;
    std::string board_info;
    std::vector<EquipmentId> equipment;
};

SystemInfo query_system_info();

// Individual benchmark entry points
std::vector<Metric> run_cpu_benchmark(const BenchOptions& opts);
std::vector<Metric> run_ram_benchmark(const BenchOptions& opts);
std::vector<Metric> run_ssd_benchmark(const BenchOptions& opts);
std::vector<Metric> run_gpu_benchmark(const BenchOptions& opts);
std::vector<Metric> run_vram_benchmark(const BenchOptions& opts);
std::vector<Metric> run_display_benchmark(const BenchOptions& opts);
std::vector<Metric> run_net_benchmark(const BenchOptions& opts);
std::vector<Metric> run_os_benchmark(const BenchOptions& opts);
std::vector<Metric> run_sensors_benchmark(const BenchOptions& opts);
int run_tui(const SystemInfo& sys, BenchOptions opts);
int run_gui(const SystemInfo& sys, BenchOptions opts);

} // namespace sysbench
