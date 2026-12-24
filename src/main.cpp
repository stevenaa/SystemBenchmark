#include "sysbench/common.hpp"
#include "sysbench/cuda_dyn.hpp"

#include <cstdlib>
#include <dirent.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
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

            std::string link_spd = read_sysfs_line(base + "/current_link_speed");
            std::string link_wid = read_sysfs_line(base + "/current_link_width");
            std::string link_str;
            if (!link_spd.empty() && !link_wid.empty()) {
                // Trim " PCIe" suffix if present
                auto pcie_pos = link_spd.find(" PCIe");
                if (pcie_pos != std::string::npos) link_spd = link_spd.substr(0, pcie_pos);
                link_str = ", " + link_spd + " x" + link_wid;
            }

            std::string pci_id = ven + ":" + dev + " (subsys " + sven + ":" + sdev + ", " + bdf +
                                 (drv.empty() ? "" : ", drv=" + drv) + link_str + ")";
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
              << "  --gui             Launch Dear ImGui desktop GUI (default when no CLI flags)\n"
              << "  --cli             Run benchmarks in terminal (CLI) mode\n"
              << "  --tui, --curses   Launch interactive ncurses TUI\n"
              << "  --all             Run all benchmarks in CLI mode\n"
              << "  --cpu             Run CPU benchmark (x86-64 asm, AVX2 FMA, primes)\n"
              << "  --ram             Run RAM bandwidth & latency benchmark\n"
              << "  --ssd             Run SSD sequential & random 4K benchmark\n"
              << "  --gpu             Run GPU compute benchmark (CUDA PTX)\n"
              << "  --vram            Run VRAM & PCIe bandwidth benchmark\n"
              << "  --display         Run screen refresh & frame-pacing benchmark\n"
              << "  --net             Run network throughput & latency benchmark\n"
              << "  --os              Run OS syscall, context-switch & page-fault benchmark\n"
              << "  --sensors         Read hardware temperatures, power & clocks (NVML/hwmon/RAPL)\n"
              << "  --quick           Shorter/faster iterations\n"
              << "  --ids             Show detected hardware & equipment IDs only\n"
              << "  --threads N       Override CPU/RAM thread count\n"
              << "  --loop N          Repeat benchmark suite N times (thermal soak)\n"
              << "  --ssd-path DIR    Directory for temporary SSD benchmark file (default: .)\n"
              << "  --save FILE       Save JSON report to FILE\n"
              << "  --compare FILE    Compare results against a saved JSON baseline\n"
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

void write_json(std::ostream& os, const sysbench::SystemInfo& info, const std::vector<sysbench::Metric>& metrics) {
    os << "{\n";
    os << "  \"system\": {\n"
       << "    \"os\": \"" << json_escape(info.os_name) << "\",\n"
       << "    \"kernel\": \"" << json_escape(info.kernel) << "\",\n"
       << "    \"cpu\": \"" << json_escape(info.cpu_model) << "\",\n"
       << "    \"logical_cpus\": " << info.logical_cpus << ",\n"
       << "    \"ram_gib\": " << std::fixed << std::setprecision(2) << info.total_ram_gb << ",\n"
       << "    \"gpu\": \"" << json_escape(info.gpu_name) << "\",\n"
       << "    \"vram_gib\": " << std::fixed << std::setprecision(2) << info.vram_total_gb << "\n"
       << "  },\n";
    os << "  \"equipment\": [\n";
    for (size_t i = 0; i < info.equipment.size(); ++i) {
        const auto& e = info.equipment[i];
        os << "    {\"kind\": \"" << json_escape(e.kind) << "\", "
           << "\"name\": \"" << json_escape(e.name) << "\", "
           << "\"id\": \"" << json_escape(e.id) << "\"}"
           << (i + 1 < info.equipment.size() ? "," : "") << "\n";
    }
    os << "  ],\n";
    os << "  \"metrics\": [\n";
    for (size_t i = 0; i < metrics.size(); ++i) {
        const auto& m = metrics[i];
        os << "    {\"category\": \"" << json_escape(m.category) << "\", "
           << "\"name\": \"" << json_escape(m.name) << "\", "
           << "\"value\": " << std::fixed << std::setprecision(2) << m.value << ", "
           << "\"unit\": \"" << json_escape(m.unit) << "\", "
           << "\"note\": \"" << json_escape(m.note) << "\"}"
           << (i + 1 < metrics.size() ? "," : "") << "\n";
    }
    os << "  ]\n}\n";
}

// Parse baseline metrics ("category", "name", "value") from a saved sysbench JSON report
std::map<std::string, double> load_baseline_metrics(const std::string& path) {
    std::map<std::string, double> baseline;
    std::ifstream f(path);
    if (!f) return baseline;
    std::string line;
    auto extract_str = [](const std::string& s, const std::string& key) -> std::string {
        std::string pat = "\"" + key + "\": \"";
        auto pos = s.find(pat);
        if (pos == std::string::npos) return "";
        pos += pat.size();
        auto end = s.find('"', pos);
        if (end == std::string::npos) return "";
        return s.substr(pos, end - pos);
    };
    auto extract_num = [](const std::string& s, const std::string& key, double& out) -> bool {
        std::string pat = "\"" + key + "\": ";
        auto pos = s.find(pat);
        if (pos == std::string::npos) return false;
        pos += pat.size();
        try {
            out = std::stod(s.substr(pos));
            return true;
        } catch (...) {
            return false;
        }
    };
    while (std::getline(f, line)) {
        std::string cat = extract_str(line, "category");
        std::string name = extract_str(line, "name");
        double val = 0.0;
        if (!cat.empty() && !name.empty() && extract_num(line, "value", val)) {
            baseline[cat + "|" + name] = val;
        }
    }
    return baseline;
}

} // namespace

int main(int argc, char** argv) {
    sysbench::BenchOptions opts;
    bool any_selected = false;

    bool ids_only = false;
    bool cli_mode = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--ids") {
            ids_only = true;
        } else if (arg == "--all") {
            opts.run_cpu = opts.run_ram = opts.run_ssd = opts.run_gpu =
                opts.run_vram = opts.run_display = opts.run_net =
                opts.run_os = opts.run_sensors = true;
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
        } else if (arg == "--os") {
            opts.run_os = any_selected = true;
        } else if (arg == "--sensors") {
            opts.run_sensors = any_selected = true;
        } else if (arg == "--quick") {
            opts.quick = true;
        } else if (arg == "--tui" || arg == "--curses") {
            opts.tui = true;
        } else if (arg == "--gui") {
            opts.gui = true;
        } else if (arg == "--cli") {
            cli_mode = true;
        } else if (arg == "--json") {
            opts.json = true;
        } else if (arg == "--threads" && i + 1 < argc) {
            opts.threads = std::atoi(argv[++i]);
        } else if (arg == "--loop" && i + 1 < argc) {
            opts.loop_count = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--ssd-path" && i + 1 < argc) {
            opts.ssd_path = argv[++i];
        } else if (arg == "--save" && i + 1 < argc) {
            opts.save_path = argv[++i];
        } else if (arg == "--compare" && i + 1 < argc) {
            opts.compare_path = argv[++i];
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!any_selected) {
        opts.run_cpu = opts.run_ram = opts.run_ssd = opts.run_gpu =
            opts.run_vram = opts.run_display = opts.run_net =
            opts.run_os = opts.run_sensors = true;
    }

    if (!opts.tui && !cli_mode && !any_selected && !ids_only && !opts.json &&
        opts.save_path.empty() && opts.compare_path.empty()) {
        opts.gui = true;
    }

    auto sys = sysbench::query_system_info();

    if (opts.gui) {
        return sysbench::run_gui(sys, opts);
    }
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
        if (opts.json) write_json(std::cout, sys, all_metrics);
        return 0;
    }

    std::map<std::string, double> baseline;
    if (!opts.compare_path.empty()) {
        baseline = load_baseline_metrics(opts.compare_path);
        if (!opts.json) {
            std::cout << "Comparing against baseline: " << opts.compare_path
                      << " (" << baseline.size() << " metrics loaded)\n\n";
        }
    }

    auto append_and_print = [&](const std::string& title, std::vector<sysbench::Metric>&& res) {
        if (!opts.json) {
            std::cout << "[" << title << "]\n";
            for (const auto& m : res) {
                std::cout << "  " << std::left << std::setw(32) << m.name
                          << std::right << std::setw(10) << std::fixed << std::setprecision(2) << m.value
                          << " " << std::left << std::setw(8) << m.unit;
                if (!baseline.empty()) {
                    auto it = baseline.find(m.category + "|" + m.name);
                    if (it != baseline.end() && it->second > 0.0) {
                        double pct = ((m.value - it->second) / it->second) * 100.0;
                        std::ostringstream ds;
                        ds << (pct >= 0.0 ? "+" : "") << std::fixed << std::setprecision(1) << pct << "%";
                        std::cout << " [" << std::right << std::setw(7) << ds.str() << "]";
                    } else {
                        std::cout << " [   --  ]";
                    }
                }
                if (!m.note.empty()) {
                    std::cout << "  (" << m.note << ")";
                }
                std::cout << "\n";
            }
            std::cout << "\n";
        }
        all_metrics.insert(all_metrics.end(), res.begin(), res.end());
    };

    for (int iter = 0; iter < opts.loop_count; ++iter) {
        if (opts.loop_count > 1 && !opts.json) {
            std::cout << "=== Iteration " << (iter + 1) << " / " << opts.loop_count << " ===\n";
        }
        if (opts.loop_count > 1 && iter == opts.loop_count - 1) {
            // Keep final iteration in all_metrics for JSON/save
            all_metrics.clear();
        }
        if (opts.run_cpu) append_and_print("CPU", sysbench::run_cpu_benchmark(opts));
        if (opts.run_ram) append_and_print("RAM", sysbench::run_ram_benchmark(opts));
        if (opts.run_ssd) append_and_print("SSD", sysbench::run_ssd_benchmark(opts));
        if (opts.run_gpu) append_and_print("GPU", sysbench::run_gpu_benchmark(opts));
        if (opts.run_vram) append_and_print("VRAM", sysbench::run_vram_benchmark(opts));
        if (opts.run_display) append_and_print("Display", sysbench::run_display_benchmark(opts));
        if (opts.run_net) append_and_print("Network", sysbench::run_net_benchmark(opts));
        if (opts.run_os) append_and_print("OS", sysbench::run_os_benchmark(opts));
        if (opts.run_sensors) append_and_print("Sensors", sysbench::run_sensors_benchmark(opts));
    }

    if (!opts.save_path.empty()) {
        std::ofstream sf(opts.save_path);
        if (sf) {
            write_json(sf, sys, all_metrics);
            if (!opts.json) {
                std::cout << "Saved JSON report to: " << opts.save_path << "\n";
            }
        } else {
            std::cerr << "Failed to write report to: " << opts.save_path << "\n";
        }
    }

    if (opts.json) {
        write_json(std::cout, sys, all_metrics);
    }

    return 0;
}
