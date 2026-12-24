#include "sysbench/common.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <dirent.h>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace sysbench {
namespace {

std::string read_line(const std::string& path) {
    std::ifstream f(path);
    std::string s;
    if (std::getline(f, s)) {
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) {
            s.pop_back();
        }
    }
    return s;
}

bool read_u64(const std::string& path, uint64_t& val) {
    std::ifstream f(path);
    if (!f) return false;
    return static_cast<bool>(f >> val);
}

struct NvmlGuard {
    void* lib = nullptr;
    int (*nvmlInit_v2)() = nullptr;
    int (*nvmlShutdown)() = nullptr;
    int (*nvmlDeviceGetHandleByIndex_v2)(unsigned int, void**) = nullptr;
    int (*nvmlDeviceGetName)(void*, char*, unsigned int) = nullptr;
    int (*nvmlDeviceGetTemperature)(void*, int, unsigned int*) = nullptr;
    int (*nvmlDeviceGetPowerUsage)(void*, unsigned int*) = nullptr;
    int (*nvmlDeviceGetClockInfo)(void*, int, unsigned int*) = nullptr;
    int (*nvmlDeviceGetCurrPcieLinkGeneration)(void*, unsigned int*) = nullptr;
    int (*nvmlDeviceGetCurrPcieLinkWidth)(void*, unsigned int*) = nullptr;
    bool ok = false;

    NvmlGuard() {
        lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) return;
        nvmlInit_v2 = reinterpret_cast<decltype(nvmlInit_v2)>(dlsym(lib, "nvmlInit_v2"));
        nvmlShutdown = reinterpret_cast<decltype(nvmlShutdown)>(dlsym(lib, "nvmlShutdown"));
        nvmlDeviceGetHandleByIndex_v2 = reinterpret_cast<decltype(nvmlDeviceGetHandleByIndex_v2)>(
            dlsym(lib, "nvmlDeviceGetHandleByIndex_v2"));
        nvmlDeviceGetName = reinterpret_cast<decltype(nvmlDeviceGetName)>(
            dlsym(lib, "nvmlDeviceGetName"));
        nvmlDeviceGetTemperature = reinterpret_cast<decltype(nvmlDeviceGetTemperature)>(
            dlsym(lib, "nvmlDeviceGetTemperature"));
        nvmlDeviceGetPowerUsage = reinterpret_cast<decltype(nvmlDeviceGetPowerUsage)>(
            dlsym(lib, "nvmlDeviceGetPowerUsage"));
        nvmlDeviceGetClockInfo = reinterpret_cast<decltype(nvmlDeviceGetClockInfo)>(
            dlsym(lib, "nvmlDeviceGetClockInfo"));
        nvmlDeviceGetCurrPcieLinkGeneration = reinterpret_cast<decltype(nvmlDeviceGetCurrPcieLinkGeneration)>(
            dlsym(lib, "nvmlDeviceGetCurrPcieLinkGeneration"));
        nvmlDeviceGetCurrPcieLinkWidth = reinterpret_cast<decltype(nvmlDeviceGetCurrPcieLinkWidth)>(
            dlsym(lib, "nvmlDeviceGetCurrPcieLinkWidth"));
        if (nvmlInit_v2 && nvmlShutdown && nvmlDeviceGetHandleByIndex_v2) {
            if (nvmlInit_v2() == 0) ok = true;
        }
    }

    ~NvmlGuard() {
        if (ok && nvmlShutdown) nvmlShutdown();
        if (lib) dlclose(lib);
    }
};

} // namespace

std::vector<Metric> run_sensors_benchmark(const BenchOptions& opts) {
    (void)opts;
    std::vector<Metric> out;

    // 1. Linux hwmon (CPU, iGPU, NVMe temperatures & power)
    if (DIR* dir = opendir("/sys/class/hwmon")) {
        struct dirent* ent;
        bool got_cpu_temp = false;
        bool got_nvme_temp = false;
        bool got_igpu_temp = false;
        while ((ent = readdir(dir)) != nullptr) {
            std::string dname = ent->d_name;
            if (dname == "." || dname == "..") continue;
            std::string base = "/sys/class/hwmon/" + dname;
            std::string name = read_line(base + "/name");
            if (name.empty()) continue;

            uint64_t mdeg = 0;
            if (!got_cpu_temp && (name == "k10temp" || name == "coretemp" || name == "zenpower")) {
                if (read_u64(base + "/temp1_input", mdeg)) {
                    out.push_back({"Sensors", "CPU Package Temp", static_cast<double>(mdeg) / 1000.0, "C", name});
                    got_cpu_temp = true;
                }
            } else if (!got_igpu_temp && name == "amdgpu") {
                if (read_u64(base + "/temp1_input", mdeg)) {
                    out.push_back({"Sensors", "AMD iGPU Temp", static_cast<double>(mdeg) / 1000.0, "C", "hwmon/amdgpu"});
                    got_igpu_temp = true;
                }
                uint64_t uw = 0;
                if (read_u64(base + "/power1_average", uw) || read_u64(base + "/power1_input", uw)) {
                    out.push_back({"Sensors", "AMD iGPU Power", static_cast<double>(uw) / 1e6, "W", "hwmon/amdgpu"});
                }
            } else if (!got_nvme_temp && name == "nvme") {
                if (read_u64(base + "/temp1_input", mdeg)) {
                    out.push_back({"Sensors", "NVMe Composite Temp", static_cast<double>(mdeg) / 1000.0, "C", "hwmon/nvme"});
                    got_nvme_temp = true;
                }
            }
        }
        closedir(dir);
    }

    // 2. RAPL CPU Package Power (sample 100ms delta if readable)
    {
        uint64_t e0 = 0, e1 = 0;
        const std::string rapl_path = "/sys/class/powercap/intel-rapl:0/energy_uj";
        if (read_u64(rapl_path, e0)) {
            auto t0 = Clock::now();
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if (read_u64(rapl_path, e1)) {
                auto t1 = Clock::now();
                double sec = elapsed_sec(t0, t1);
                if (e1 >= e0 && sec > 0.0) {
                    double watts = (static_cast<double>(e1 - e0) / 1e6) / sec;
                    out.push_back({"Sensors", "CPU Package Power", watts, "W", "RAPL"});
                }
            }
        }
    }

    // 3. NVIDIA NVML Telemetry (temp, power, clocks, PCIe link)
    {
        NvmlGuard nvml;
        void* dev = nullptr;
        if (nvml.ok && nvml.nvmlDeviceGetHandleByIndex_v2(0, &dev) == 0) {
            char name_buf[96] = {0};
            if (nvml.nvmlDeviceGetName) nvml.nvmlDeviceGetName(dev, name_buf, sizeof(name_buf));
            std::string gpu_note = name_buf[0] ? std::string(name_buf) : "NVML";

            unsigned int temp = 0;
            if (nvml.nvmlDeviceGetTemperature && nvml.nvmlDeviceGetTemperature(dev, 0, &temp) == 0) {
                out.push_back({"Sensors", "NVIDIA GPU Temp", static_cast<double>(temp), "C", gpu_note});
            }
            unsigned int mw = 0;
            if (nvml.nvmlDeviceGetPowerUsage && nvml.nvmlDeviceGetPowerUsage(dev, &mw) == 0) {
                out.push_back({"Sensors", "NVIDIA GPU Power", static_cast<double>(mw) / 1000.0, "W", gpu_note});
            }
            unsigned int gclk = 0, mclk = 0;
            if (nvml.nvmlDeviceGetClockInfo && nvml.nvmlDeviceGetClockInfo(dev, 0, &gclk) == 0) {
                std::string pcie_note = gpu_note;
                unsigned int gen = 0, width = 0;
                if (nvml.nvmlDeviceGetCurrPcieLinkGeneration && nvml.nvmlDeviceGetCurrPcieLinkWidth &&
                    nvml.nvmlDeviceGetCurrPcieLinkGeneration(dev, &gen) == 0 &&
                    nvml.nvmlDeviceGetCurrPcieLinkWidth(dev, &width) == 0) {
                    pcie_note = "PCIe Gen" + std::to_string(gen) + " x" + std::to_string(width);
                }
                out.push_back({"Sensors", "NVIDIA Graphics Clock", static_cast<double>(gclk), "MHz", pcie_note});
            }
            if (nvml.nvmlDeviceGetClockInfo && nvml.nvmlDeviceGetClockInfo(dev, 2, &mclk) == 0) {
                out.push_back({"Sensors", "NVIDIA Memory Clock", static_cast<double>(mclk), "MHz", gpu_note});
            }
        }
    }

    if (out.empty()) {
        out.push_back({"Sensors", "Hardware Sensors", 0.0, "", "no readable sensors"});
    }

    return out;
}

} // namespace sysbench
