#include "common.hpp"
#include "cuda_dyn.hpp"

#include <cstdlib>
#include <dirent.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/utsname.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace sysbench {
namespace {

std::string read_sysfs_line(const std::string& path) {
    std::ifstream f(path);
    std::string s;
    if (std::getline(f, s)) {
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) {
            s.pop_back();
        }
    }
    return s;
}

std::string strip_0x(std::string s) {
    if (s.rfind("0x", 0) == 0 || s.rfind("0X", 0) == 0) {
        return s.substr(2);
    }
    return s;
}

std::string read_symlink_basename(const std::string& path) {
    char buf[512];
    ssize_t n = readlink(path.c_str(), buf, sizeof(buf) - 1);
    if (n <= 0) return "";
    buf[n] = '\0';
    std::string full(buf);
    auto pos = full.rfind('/');
    return (pos != std::string::npos) ? full.substr(pos + 1) : full;
}

} // namespace

SystemInfo query_system_info() {
    SystemInfo info;
    info.logical_cpus = static_cast<int>(std::thread::hardware_concurrency());

    // OS
    {
        std::ifstream f("/etc/os-release");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("PRETTY_NAME=", 0) == 0) {
                std::string val = line.substr(12);
                if (val.size() >= 2 && val.front() == '"' && val.back() == '"') {
                    val = val.substr(1, val.size() - 2);
                }
                info.os_name = val;
                break;
            }
        }
    }

    // Kernel
    {
        utsname uts{};
        if (uname(&uts) == 0) {
            info.kernel = std::string(uts.sysname) + " " + uts.release;
        }
    }

    // CPU model & IDs
    std::string cpu_vendor, cpu_family, cpu_mod_id, cpu_step;
    {
        std::ifstream f("/proc/cpuinfo");
        std::string line;
        while (std::getline(f, line)) {
            auto colon = line.find(':');
            if (colon == std::string::npos) continue;
            std::string key = line.substr(0, colon);
            while (!key.empty() && (key.back() == ' ' || key.back() == '\t')) key.pop_back();
            std::string val = line.substr(colon + 1);
            size_t first = val.find_first_not_of(" \t");
            val = (first == std::string::npos) ? "" : val.substr(first);

            if (key == "vendor_id" && cpu_vendor.empty()) cpu_vendor = val;
            else if (key == "cpu family" && cpu_family.empty()) cpu_family = val;
            else if (key == "model" && cpu_mod_id.empty()) cpu_mod_id = val;
            else if (key == "model name" && info.cpu_model.empty()) info.cpu_model = val;
            else if (key == "stepping" && cpu_step.empty()) cpu_step = val;

            if (!cpu_vendor.empty() && !cpu_family.empty() && !cpu_mod_id.empty() &&
                !info.cpu_model.empty() && !cpu_step.empty()) {
                break;
            }
        }
    }

    // RAM
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        uint64_t kb = 0;
        std::string unit;
        while (f >> key >> kb >> unit) {
            if (key == "MemTotal:") {
                info.total_ram_gb = static_cast<double>(kb) / (1024.0 * 1024.0);
                break;
            }
        }
    }

    // GPU + VRAM
    {
        cuda_dyn::ContextGuard ctx;
        if (ctx.create(0)) {
            info.gpu_name = ctx.dev_name;
            size_t free_b = 0, total_b = 0;
            if (ctx.api->cuMemGetInfo_v2(&free_b, &total_b) == cuda_dyn::CUDA_SUCCESS) {
                info.vram_total_gb = static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0);
            }
        }
    }

    // DMI / System Board
    {
        std::string vendor = read_sysfs_line("/sys/class/dmi/id/sys_vendor");
        std::string prod = read_sysfs_line("/sys/class/dmi/id/product_name");
        std::string board = read_sysfs_line("/sys/class/dmi/id/board_name");
        if (!vendor.empty() || !prod.empty()) {
            info.board_info = vendor + " " + prod + (board.empty() ? "" : " (Board: " + board + ")");
            info.equipment.push_back({"System", info.board_info, "DMI"});
        }
    }

    // CPU ID
    if (!info.cpu_model.empty()) {
        std::string cid = cpu_vendor + " fam=" + cpu_family + " mod=" + cpu_mod_id +
                          " step=" + cpu_step + " (" + std::to_string(info.logical_cpus) + "T)";
        info.equipment.push_back({"CPU", info.cpu_model, cid});
    }

    // PCI Devices (GPUs, NVMe controllers)
    if (DIR* dir = opendir("/sys/bus/pci/devices")) {
        struct dirent* ent;
        while ((ent = readdir(dir)) != nullptr) {
            std::string bdf = ent->d_name;
            if (bdf == "." || bdf == "..") continue;
            std::string base = "/sys/bus/pci/devices/" + bdf;
            std::string cls = read_sysfs_line(base + "/class");
            std::string ven = strip_0x(read_sysfs_line(base + "/vendor"));
            std::string dev = strip_0x(read_sysfs_line(base + "/device"));
            std::string sven = strip_0x(read_sysfs_line(base + "/subsystem_vendor"));
            std::string sdev = strip_0x(read_sysfs_line(base + "/subsystem_device"));
            std::string drv = read_symlink_basename(base + "/driver");
            if (ven.empty() || dev.empty()) continue;

            std::string pci_id = ven + ":" + dev + " (subsys " + sven + ":" + sdev + ", " + bdf +
                                 (drv.empty() ? "" : ", drv=" + drv) + ")";
            if (cls.rfind("0x03", 0) == 0) {
                std::string label = (ven == "10de") ? (!info.gpu_name.empty() ? info.gpu_name : "NVIDIA GPU")
                                  : (ven == "1002") ? "AMD Radeon iGPU"
                                                    : "Display Controller";
                info.equipment.push_back({"GPU", label, pci_id});
            } else if (cls.rfind("0x0108", 0) == 0) {
                info.equipment.push_back({"NVMe", "NVMe Controller", pci_id});
            }
        }
        closedir(dir);
    }

    // Block / NVMe drive models & firmware
    if (DIR* dir = opendir("/sys/block")) {
        struct dirent* ent;
        while ((ent = readdir(dir)) != nullptr) {
            std::string blk = ent->d_name;
            if (blk.rfind("nvme", 0) != 0) continue;
            std::string base = "/sys/block/" + blk + "/device";
            std::string model = read_sysfs_line(base + "/model");
            std::string fw = read_sysfs_line(base + "/firmware_rev");
            std::string ser = read_sysfs_line(base + "/serial");
            if (!model.empty()) {
                info.equipment.push_back({"Storage", blk + ": " + model,
                                          "FW=" + fw + (ser.empty() ? "" : " SN=" + ser)});
            }
        }
        closedir(dir);
    }

    // Network interfaces
    if (DIR* dir = opendir("/sys/class/net")) {
        struct dirent* ent;
        while ((ent = readdir(dir)) != nullptr) {
            std::string ifname = ent->d_name;
            if (ifname == "." || ifname == ".." || ifname == "lo") continue;
            std::string base = "/sys/class/net/" + ifname + "/device";
            std::string ven = strip_0x(read_sysfs_line(base + "/vendor"));
            std::string dev = strip_0x(read_sysfs_line(base + "/device"));
            if (!ven.empty() && !dev.empty()) {
                std::string sven = strip_0x(read_sysfs_line(base + "/subsystem_vendor"));
                std::string sdev = strip_0x(read_sysfs_line(base + "/subsystem_device"));
                std::string drv = read_symlink_basename(base + "/driver");
                info.equipment.push_back({"Network", ifname,
                                          ven + ":" + dev + " (subsys " + sven + ":" + sdev +
                                          (drv.empty() ? "" : ", drv=" + drv) + ")"});
            }
        }
        closedir(dir);
    }

    return info;
}

} // namespace sysbench

namespace {

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "Options:\n"
              << "  --all             Run all benchmarks (default if no subsystem selected)\n"
              << "  --cpu             Run CPU benchmark (x86-64 asm, AVX2 FMA, primes)\n"
              << "  --ram             Run RAM bandwidth & latency benchmark\n"
              << "  --ssd             Run SSD sequential & random 4K benchmark\n"
              << "  --gpu             Run GPU compute benchmark (CUDA PTX)\n"
              << "  --vram            Run VRAM & PCIe bandwidth benchmark\n"
              << "  --display         Run screen refresh & frame-pacing benchmark\n"
              << "  --net             Run network throughput & latency benchmark\n"
              << "  --quick           Shorter/faster iterations\n"
              << "  --tui, --curses   Launch interactive ncurses TUI\n"
              << "  --ids             Show detected hardware & equipment IDs only\n"
              << "  --threads N       Override CPU/RAM thread count\n"
              << "  --ssd-path DIR    Directory for temporary SSD benchmark file (default: .)\n"
              << "  --json            Output results as JSON\n"
              << "  -h, --help        Show this help\n";
}

std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else out += c;
    }
    return out;
}

void print_json(const sysbench::SystemInfo& info, const std::vector<sysbench::Metric>& metrics) {
    std::cout << "{\n";
    std::cout << "  \"system\": {\n"
              << "    \"os\": \"" << json_escape(info.os_name) << "\",\n"
              << "    \"kernel\": \"" << json_escape(info.kernel) << "\",\n"
              << "    \"cpu\": \"" << json_escape(info.cpu_model) << "\",\n"
              << "    \"logical_cpus\": " << info.logical_cpus << ",\n"
              << "    \"ram_gib\": " << std::fixed << std::setprecision(2) << info.total_ram_gb << ",\n"
              << "    \"gpu\": \"" << json_escape(info.gpu_name) << "\",\n"
              << "    \"vram_gib\": " << std::fixed << std::setprecision(2) << info.vram_total_gb << "\n"
              << "  },\n";
    std::cout << "  \"equipment\": [\n";
    for (size_t i = 0; i < info.equipment.size(); ++i) {
        const auto& e = info.equipment[i];
        std::cout << "    {\"kind\": \"" << json_escape(e.kind) << "\", "
                  << "\"name\": \"" << json_escape(e.name) << "\", "
                  << "\"id\": \"" << json_escape(e.id) << "\"}"
                  << (i + 1 < info.equipment.size() ? "," : "") << "\n";
    }
    std::cout << "  ],\n";
    std::cout << "  \"metrics\": [\n";
    for (size_t i = 0; i < metrics.size(); ++i) {
        const auto& m = metrics[i];
        std::cout << "    {\"category\": \"" << json_escape(m.category) << "\", "
                  << "\"name\": \"" << json_escape(m.name) << "\", "
                  << "\"value\": " << std::fixed << std::setprecision(2) << m.value << ", "
                  << "\"unit\": \"" << json_escape(m.unit) << "\", "
                  << "\"note\": \"" << json_escape(m.note) << "\"}"
                  << (i + 1 < metrics.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n}\n";
}

} // namespace

int main(int argc, char** argv) {
    sysbench::BenchOptions opts;
    bool any_selected = false;

    bool ids_only = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--ids") {
            ids_only = true;
        } else if (arg == "--all") {
            opts.run_cpu = opts.run_ram = opts.run_ssd = opts.run_gpu =
                opts.run_vram = opts.run_display = opts.run_net = true;
            any_selected = true;
        } else if (arg == "--cpu") {
            opts.run_cpu = any_selected = true;
        } else if (arg == "--ram") {
            opts.run_ram = any_selected = true;
        } else if (arg == "--ssd") {
            opts.run_ssd = any_selected = true;
        } else if (arg == "--gpu") {
            opts.run_gpu = any_selected = true;
        } else if (arg == "--vram") {
            opts.run_vram = any_selected = true;
        } else if (arg == "--display") {
            opts.run_display = any_selected = true;
        } else if (arg == "--net") {
            opts.run_net = any_selected = true;
        } else if (arg == "--quick") {
            opts.quick = true;
        } else if (arg == "--tui" || arg == "--curses") {
            opts.tui = true;
        } else if (arg == "--json") {
            opts.json = true;
        } else if (arg == "--threads" && i + 1 < argc) {
            opts.threads = std::atoi(argv[++i]);
        } else if (arg == "--ssd-path" && i + 1 < argc) {
            opts.ssd_path = argv[++i];
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!any_selected) {
        opts.run_cpu = opts.run_ram = opts.run_ssd = opts.run_gpu =
            opts.run_vram = opts.run_display = opts.run_net = true;
    }

    auto sys = sysbench::query_system_info();

    if (opts.tui) {
        return sysbench::run_tui(sys, opts);
    }

    if (!opts.json) {
        std::cout << "====================================================================\n";
        std::cout << " System Benchmark Suite (C++20 / x86-64 ASM / AVX2 / CUDA PTX)\n";
        std::cout << "====================================================================\n";
        if (!sys.os_name.empty()) std::cout << " OS     : " << sys.os_name << " (" << sys.kernel << ")\n";
        if (!sys.cpu_model.empty()) std::cout << " CPU    : " << sys.cpu_model << " (" << sys.logical_cpus << " threads)\n";
        std::cout << " RAM    : " << std::fixed << std::setprecision(1) << sys.total_ram_gb << " GiB\n";
        if (!sys.gpu_name.empty()) {
            std::cout << " GPU    : " << sys.gpu_name << " (" << std::setprecision(2) << sys.vram_total_gb << " GiB VRAM)\n";
        }
        if (!sys.board_info.empty()) {
            std::cout << " System : " << sys.board_info << "\n";
        }
        std::cout << "====================================================================\n";
        if (!sys.equipment.empty()) {
            std::cout << "\n[Equipment IDs]\n";
            for (const auto& e : sys.equipment) {
                std::cout << "  " << std::left << std::setw(10) << e.kind
                          << std::setw(36) << e.name << " " << e.id << "\n";
            }
        }
        std::cout << "\n";
    }

    std::vector<sysbench::Metric> all_metrics;
    if (ids_only) {
        if (opts.json) print_json(sys, all_metrics);
        return 0;
    }

    auto append_and_print = [&](const std::string& title, std::vector<sysbench::Metric>&& res) {
        if (!opts.json) {
            std::cout << "[" << title << "]\n";
            for (const auto& m : res) {
                std::cout << "  " << std::left << std::setw(32) << m.name
                          << std::right << std::setw(10) << std::fixed << std::setprecision(2) << m.value
                          << " " << std::left << std::setw(8) << m.unit;
                if (!m.note.empty()) {
                    std::cout << "  (" << m.note << ")";
                }
                std::cout << "\n";
            }
            std::cout << "\n";
        }
        all_metrics.insert(all_metrics.end(), res.begin(), res.end());
    };

    if (opts.run_cpu) append_and_print("CPU", sysbench::run_cpu_benchmark(opts));
    if (opts.run_ram) append_and_print("RAM", sysbench::run_ram_benchmark(opts));
    if (opts.run_ssd) append_and_print("SSD", sysbench::run_ssd_benchmark(opts));
    if (opts.run_gpu) append_and_print("GPU", sysbench::run_gpu_benchmark(opts));
    if (opts.run_vram) append_and_print("VRAM", sysbench::run_vram_benchmark(opts));
    if (opts.run_display) append_and_print("Display", sysbench::run_display_benchmark(opts));
    if (opts.run_net) append_and_print("Network", sysbench::run_net_benchmark(opts));

    if (opts.json) {
        print_json(sys, all_metrics);
    }

    return 0;
}
