#include "sysbench/common.hpp"

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

#include <GLFW/glfw3.h>
#include <png.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace sysbench {
namespace {

enum class GuiSubState { Idle, Running, Done };
enum class GuiTheme { System = 0, Dark = 1, Light = 2 };

struct GuiSubsystem {
    std::string label;
    bool selected = true;
    GuiSubState state = GuiSubState::Idle;
    std::vector<Metric> (*runner)(const BenchOptions&) = nullptr;
};

std::string to_lower_str(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

bool detect_system_dark_theme() {
    // 1. Check KDE Plasma ~/.config/kdeglobals
    if (const char* home = std::getenv("HOME")) {
        std::ifstream f(std::string(home) + "/.config/kdeglobals");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("ColorScheme=", 0) == 0 || line.rfind("LookAndFeelPackage=", 0) == 0) {
                std::string low = to_lower_str(line);
                if (low.find("dark") != std::string::npos) return true;
                if (low.find("light") != std::string::npos) return false;
            }
        }
    }
    // 2. Check GTK_THEME environment variable
    if (const char* gtk = std::getenv("GTK_THEME")) {
        std::string low = to_lower_str(gtk);
        if (low.find("dark") != std::string::npos) return true;
        if (low.find("light") != std::string::npos) return false;
    }
    // 3. Fallback: gsettings (GNOME / xdg-desktop-portal)
    if (FILE* p = popen("gsettings get org.gnome.desktop.interface color-scheme 2>/dev/null", "r")) {
        char buf[128] = {0};
        if (fgets(buf, sizeof(buf), p)) {
            pclose(p);
            std::string low = to_lower_str(buf);
            if (low.find("prefer-dark") != std::string::npos) return true;
            if (low.find("prefer-light") != std::string::npos || low.find("default") != std::string::npos) {
                return false;
            }
        } else {
            pclose(p);
        }
    }
    return true;
}

ImVec4 category_vec_color(const std::string& cat, bool dark) {
    if (dark) {
        if (cat == "CPU" || cat == "OS") return ImVec4(0.30f, 0.85f, 0.95f, 1.0f);
        if (cat == "RAM") return ImVec4(0.35f, 0.90f, 0.45f, 1.0f);
        if (cat == "SSD" || cat == "Storage" || cat == "NVMe" || cat == "Sensors") {
            return ImVec4(0.95f, 0.80f, 0.25f, 1.0f);
        }
        if (cat == "GPU") return ImVec4(0.90f, 0.45f, 0.95f, 1.0f);
        if (cat == "VRAM") return ImVec4(0.45f, 0.65f, 1.00f, 1.0f);
        if (cat == "Display" || cat == "System") return ImVec4(0.95f, 0.40f, 0.40f, 1.0f);
        if (cat == "Network") return ImVec4(0.85f, 0.85f, 0.90f, 1.0f);
        return ImVec4(0.80f, 0.80f, 0.80f, 1.0f);
    } else {
        if (cat == "CPU" || cat == "OS") return ImVec4(0.00f, 0.45f, 0.65f, 1.0f);
        if (cat == "RAM") return ImVec4(0.05f, 0.52f, 0.18f, 1.0f);
        if (cat == "SSD" || cat == "Storage" || cat == "NVMe" || cat == "Sensors") {
            return ImVec4(0.68f, 0.42f, 0.00f, 1.0f);
        }
        if (cat == "GPU") return ImVec4(0.58f, 0.12f, 0.65f, 1.0f);
        if (cat == "VRAM") return ImVec4(0.12f, 0.35f, 0.78f, 1.0f);
        if (cat == "Display" || cat == "System") return ImVec4(0.75f, 0.12f, 0.12f, 1.0f);
        if (cat == "Network") return ImVec4(0.25f, 0.28f, 0.35f, 1.0f);
        return ImVec4(0.20f, 0.20f, 0.20f, 1.0f);
    }
}

ImVec4 metric_vec_color(const Metric& m, bool dark) {
    if (m.name.find("iGPU") != std::string::npos || m.note.find("Radeon") != std::string::npos) {
        if (dark) {
            return (m.category == "VRAM") ? ImVec4(0.30f, 0.85f, 0.95f, 1.0f)
                                          : ImVec4(0.35f, 0.90f, 0.45f, 1.0f);
        } else {
            return (m.category == "VRAM") ? ImVec4(0.00f, 0.45f, 0.65f, 1.0f)
                                          : ImVec4(0.05f, 0.52f, 0.18f, 1.0f);
        }
    }
    return category_vec_color(m.category, dark);
}

ImVec4 equipment_vec_color(const EquipmentId& e, bool dark) {
    if (e.name.find("iGPU") != std::string::npos || e.name.find("Radeon") != std::string::npos) {
        return dark ? ImVec4(0.35f, 0.90f, 0.45f, 1.0f) : ImVec4(0.05f, 0.52f, 0.18f, 1.0f);
    }
    return category_vec_color(e.kind, dark);
}

bool apply_gui_theme(GuiTheme theme) {
    bool dark = (theme == GuiTheme::Dark) ||
                (theme == GuiTheme::System && detect_system_dark_theme());

    ImGuiStyle& s = ImGui::GetStyle();
    s.WindowRounding = 6.0f;
    s.FrameRounding = 4.0f;
    s.ChildRounding = 6.0f;
    s.GrabRounding = 4.0f;
    s.TabRounding = 4.0f;
    s.FramePadding = ImVec2(8, 5);
    s.ItemSpacing = ImVec2(8, 6);
    s.WindowPadding = ImVec2(12, 12);

    ImVec4* c = s.Colors;
    if (dark) {
        ImGui::StyleColorsDark();
        c[ImGuiCol_WindowBg] = ImVec4(0.08f, 0.09f, 0.11f, 1.0f);
        c[ImGuiCol_ChildBg] = ImVec4(0.11f, 0.12f, 0.15f, 1.0f);
        c[ImGuiCol_Header] = ImVec4(0.20f, 0.35f, 0.55f, 0.60f);
        c[ImGuiCol_HeaderHovered] = ImVec4(0.26f, 0.45f, 0.70f, 0.80f);
        c[ImGuiCol_Button] = ImVec4(0.18f, 0.24f, 0.34f, 1.0f);
        c[ImGuiCol_ButtonHovered] = ImVec4(0.25f, 0.36f, 0.52f, 1.0f);
        c[ImGuiCol_ButtonActive] = ImVec4(0.15f, 0.28f, 0.45f, 1.0f);
        c[ImGuiCol_FrameBg] = ImVec4(0.15f, 0.17f, 0.21f, 1.0f);
        c[ImGuiCol_PlotHistogram] = ImVec4(0.26f, 0.59f, 0.98f, 0.85f);
    } else {
        ImGui::StyleColorsLight();
        c[ImGuiCol_WindowBg] = ImVec4(0.94f, 0.95f, 0.97f, 1.0f);
        c[ImGuiCol_ChildBg] = ImVec4(0.99f, 0.99f, 1.00f, 1.0f);
        c[ImGuiCol_Border] = ImVec4(0.80f, 0.82f, 0.86f, 1.0f);
        c[ImGuiCol_Header] = ImVec4(0.75f, 0.85f, 0.96f, 0.80f);
        c[ImGuiCol_HeaderHovered] = ImVec4(0.65f, 0.78f, 0.94f, 0.90f);
        c[ImGuiCol_Button] = ImVec4(0.86f, 0.89f, 0.94f, 1.0f);
        c[ImGuiCol_ButtonHovered] = ImVec4(0.76f, 0.82f, 0.90f, 1.0f);
        c[ImGuiCol_ButtonActive] = ImVec4(0.66f, 0.75f, 0.86f, 1.0f);
        c[ImGuiCol_FrameBg] = ImVec4(0.90f, 0.92f, 0.95f, 1.0f);
        c[ImGuiCol_TableHeaderBg] = ImVec4(0.88f, 0.90f, 0.94f, 1.0f);
        c[ImGuiCol_TableRowBgAlt] = ImVec4(0.95f, 0.96f, 0.98f, 1.0f);
        c[ImGuiCol_PlotHistogram] = ImVec4(0.15f, 0.45f, 0.85f, 0.85f);
    }
    return dark;
}

std::string json_esc(const std::string& s) {
    std::string out;
    for (char ch : s) {
        if (ch == '"') out += "\\\"";
        else if (ch == '\\') out += "\\\\";
        else out += ch;
    }
    return out;
}

std::map<std::string, double> parse_baseline_json(const std::string& path) {
    std::map<std::string, double> base;
    std::ifstream f(path);
    if (!f) return base;
    std::string line;
    auto ext_str = [](const std::string& s, const std::string& key) -> std::string {
        std::string pat = "\"" + key + "\": \"";
        auto pos = s.find(pat);
        if (pos == std::string::npos) return "";
        pos += pat.size();
        auto end = s.find('"', pos);
        return (end == std::string::npos) ? "" : s.substr(pos, end - pos);
    };
    auto ext_num = [](const std::string& s, const std::string& key, double& out) -> bool {
        std::string pat = "\"" + key + "\": ";
        auto pos = s.find(pat);
        if (pos == std::string::npos) return false;
        try {
            out = std::stod(s.substr(pos + pat.size()));
            return true;
        } catch (...) {
            return false;
        }
    };
    while (std::getline(f, line)) {
        std::string cat = ext_str(line, "category");
        std::string name = ext_str(line, "name");
        double val = 0.0;
        if (!cat.empty() && !name.empty() && ext_num(line, "value", val)) {
            base[cat + "|" + name] = val;
        }
    }
    return base;
}

struct GuiSettings {
    int theme_idx = 0;
    int font_px = 15;
    bool quick = false;
    bool live_sensors = false;
    float sidebar_w = 240.0f;
    float results_ratio = 0.68f;
};

std::string settings_file_path() {
    const char* home = std::getenv("HOME");
    if (!home) return "";
    return std::string(home) + "/.config/sysbench/settings.conf";
}

GuiSettings load_gui_settings(bool cli_quick) {
    GuiSettings gs;
    gs.quick = cli_quick;
    std::string p = settings_file_path();
    if (p.empty()) return gs;
    std::ifstream f(p);
    std::string line;
    while (std::getline(f, line)) {
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = line.substr(0, eq);
        std::string v = line.substr(eq + 1);
        try {
            if (k == "theme") gs.theme_idx = std::clamp(std::stoi(v), 0, 2);
            else if (k == "font_px") gs.font_px = std::clamp(std::stoi(v), 11, 24);
            else if (k == "quick" && !cli_quick) gs.quick = (std::stoi(v) != 0);
            else if (k == "live_sensors") gs.live_sensors = (std::stoi(v) != 0);
            else if (k == "sidebar_w") gs.sidebar_w = std::clamp(std::stof(v), 160.0f, 600.0f);
            else if (k == "results_ratio") gs.results_ratio = std::clamp(std::stof(v), 0.20f, 0.85f);
        } catch (...) {}
    }
    return gs;
}

void save_gui_settings(const GuiSettings& gs) {
    std::string p = settings_file_path();
    if (p.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(p).parent_path(), ec);
    std::ofstream f(p);
    if (!f) return;
    f << "theme=" << gs.theme_idx << "\n"
      << "font_px=" << gs.font_px << "\n"
      << "quick=" << (gs.quick ? 1 : 0) << "\n"
      << "live_sensors=" << (gs.live_sensors ? 1 : 0) << "\n"
      << "sidebar_w=" << gs.sidebar_w << "\n"
      << "results_ratio=" << gs.results_ratio << "\n";
}

std::string pick_json_file_dialog() {
    const char* cmd =
        "kdialog --getopenfilename . \"*.json|JSON Reports\" 2>/dev/null || "
        "zenity --file-selection --file-filter=\"*.json\" 2>/dev/null";
    if (FILE* p = popen(cmd, "r")) {
        char buf[1024] = {0};
        std::string res;
        if (fgets(buf, sizeof(buf), p)) {
            res = buf;
            while (!res.empty() && (res.back() == '\n' || res.back() == '\r')) res.pop_back();
        }
        pclose(p);
        return res;
    }
    return "";
}

bool load_png_rgba(const char* path, int& out_w, int& out_h, std::vector<unsigned char>& out_px) {
    FILE* fp = std::fopen(path, "rb");
    if (!fp) return false;
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) { std::fclose(fp); return false; }
    png_infop info = png_create_info_struct(png);
    if (!info) { png_destroy_read_struct(&png, nullptr, nullptr); std::fclose(fp); return false; }
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, nullptr);
        std::fclose(fp);
        return false;
    }
    png_init_io(png, fp);
    png_read_info(png, info);
    out_w = static_cast<int>(png_get_image_width(png, info));
    out_h = static_cast<int>(png_get_image_height(png, info));
    png_byte color_type = png_get_color_type(png, info);
    png_byte bit_depth = png_get_bit_depth(png, info);
    if (bit_depth == 16) png_set_strip_16(png);
    if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png);
    if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
    if (color_type == PNG_COLOR_TYPE_RGB || color_type == PNG_COLOR_TYPE_GRAY ||
        color_type == PNG_COLOR_TYPE_PALETTE) {
        png_set_filler(png, 0xFF, PNG_FILLER_AFTER);
    }
    if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA) {
        png_set_gray_to_rgb(png);
    }
    png_read_update_info(png, info);
    out_px.resize(static_cast<size_t>(out_w) * out_h * 4);
    std::vector<png_bytep> rows(static_cast<size_t>(out_h));
    for (int y = 0; y < out_h; ++y) {
        rows[y] = out_px.data() + static_cast<size_t>(y) * out_w * 4;
    }
    png_read_image(png, rows.data());
    png_destroy_read_struct(&png, &info, nullptr);
    std::fclose(fp);
    return true;
}

} // namespace

int run_gui(const SystemInfo& sys, BenchOptions opts) {
    if (!glfwInit()) {
        std::fprintf(stderr, "Failed to initialize GLFW for Dear ImGui GUI.\n");
        return 1;
    }

    const char* glsl_version = "#version 130";
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 0);
#ifdef GLFW_WAYLAND_APP_ID
    glfwWindowHintString(GLFW_WAYLAND_APP_ID, "sysbench");
#endif
#ifdef GLFW_X11_CLASS_NAME
    glfwWindowHintString(GLFW_X11_CLASS_NAME, "sysbench");
#endif

    GLFWwindow* window = glfwCreateWindow(1360, 840, "System Benchmark Suite (Dear ImGui)", nullptr, nullptr);
    if (!window) {
        std::fprintf(stderr, "Failed to create GLFW window.\n");
        glfwTerminate();
        return 1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    // Set window icon from PNG if available + upload OpenGL texture for header
    GLuint icon_tex = 0;
    {
        const char* icon_paths[] = {
#ifdef SYSBENCH_ICON_PATH
            SYSBENCH_ICON_PATH,
#endif
            "assets/sysbench_icon.png",
            "../assets/sysbench_icon.png"
        };
        for (const char* ipath : icon_paths) {
            int iw = 0, ih = 0;
            std::vector<unsigned char> px;
            if (load_png_rgba(ipath, iw, ih, px)) {
                GLFWimage gimg{iw, ih, px.data()};
                glfwSetWindowIcon(window, 1, &gimg);

                glGenTextures(1, &icon_tex);
                glBindTexture(GL_TEXTURE_2D, icon_tex);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, iw, ih, 0, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
                glBindTexture(GL_TEXTURE_2D, 0);
                break;
            }
        }
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;

    float base_font_px = 13.0f;
    const char* ttf_candidates[] = {
        "/usr/share/fonts/adwaita-sans-fonts/AdwaitaSans-Regular.ttf",
        "/usr/share/fonts/google-carlito-fonts/Carlito-Regular.ttf",
        "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    };
    bool loaded_ttf = false;
    for (const char* ttf : ttf_candidates) {
        std::ifstream f(ttf);
        if (f.good()) {
            if (io.Fonts->AddFontFromFileTTF(ttf, 20.0f) != nullptr) {
                base_font_px = 20.0f;
                loaded_ttf = true;
                break;
            }
        }
    }
    if (!loaded_ttf) {
        io.Fonts->AddFontDefault();
    }

    GuiSettings gs = load_gui_settings(opts.quick);
    opts.quick = gs.quick;

    int font_px = gs.font_px;
    io.FontGlobalScale = static_cast<float>(font_px) / base_font_px;

    float sidebar_w = gs.sidebar_w;
    float results_ratio = gs.results_ratio;

    int theme_idx = gs.theme_idx; // 0 = System, 1 = Dark, 2 = Light
    bool is_dark = apply_gui_theme(static_cast<GuiTheme>(theme_idx));

    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init(glsl_version);

    std::vector<GuiSubsystem> items = {
        {"CPU", opts.run_cpu, GuiSubState::Idle, run_cpu_benchmark},
        {"RAM", opts.run_ram, GuiSubState::Idle, run_ram_benchmark},
        {"SSD", opts.run_ssd, GuiSubState::Idle, run_ssd_benchmark},
        {"GPU", opts.run_gpu, GuiSubState::Idle, run_gpu_benchmark},
        {"VRAM", opts.run_vram, GuiSubState::Idle, run_vram_benchmark},
        {"Display", opts.run_display, GuiSubState::Idle, run_display_benchmark},
        {"Network", opts.run_net, GuiSubState::Idle, run_net_benchmark},
        {"OS", opts.run_os, GuiSubState::Idle, run_os_benchmark},
        {"Sensors", opts.run_sensors, GuiSubState::Idle, run_sensors_benchmark},
    };

    std::mutex data_mtx;
    std::vector<Metric> results;
    std::map<std::string, double> baseline_map;
    if (!opts.compare_path.empty()) {
        baseline_map = parse_baseline_json(opts.compare_path);
    }
    std::atomic<bool> running_job{false};
    std::atomic<bool> cancel_requested{false};
    std::atomic<int> completed_count{0};
    std::atomic<int> total_count{0};
    std::string status_msg = "Ready. Select subsystems and click Run.";
    std::thread worker;
    char filter_buf[128] = {0};

    // Live sensors background poller + 60-sample sparkline history
    bool live_sensors = gs.live_sensors;
    std::mutex sensor_mtx;
    std::vector<Metric> live_sensor_data;
    std::vector<float> hist_cpu_temp;
    std::vector<float> hist_gpu_temp;
    std::vector<float> hist_gpu_power;
    std::atomic<bool> sensor_stop{false};
    std::atomic<bool> sensor_enabled{live_sensors};
    std::thread sensor_thread([&]() {
        BenchOptions sopts;
        auto push_hist = [](std::vector<float>& v, float val) {
            v.push_back(val);
            if (v.size() > 60) v.erase(v.begin());
        };
        while (!sensor_stop.load()) {
            if (sensor_enabled.load()) {
                auto s = run_sensors_benchmark(sopts);
                {
                    std::lock_guard<std::mutex> lk(sensor_mtx);
                    live_sensor_data = s;
                    for (const auto& m : s) {
                        if (m.name == "CPU Package Temp") push_hist(hist_cpu_temp, static_cast<float>(m.value));
                        else if (m.name == "NVIDIA GPU Temp") push_hist(hist_gpu_temp, static_cast<float>(m.value));
                        else if (m.name == "NVIDIA GPU Power") push_hist(hist_gpu_power, static_cast<float>(m.value));
                    }
                }
            }
            for (int i = 0; i < 10 && !sensor_stop.load(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }
    });

    auto start_job = [&](int single_idx) {
        if (running_job.load()) return;
        if (worker.joinable()) worker.join();

        std::vector<int> to_run;
        if (single_idx >= 0) {
            to_run.push_back(single_idx);
        } else {
            for (size_t i = 0; i < items.size(); ++i) {
                if (items[i].selected) to_run.push_back(static_cast<int>(i));
            }
        }
        if (to_run.empty()) {
            std::lock_guard<std::mutex> lk(data_mtx);
            status_msg = "No subsystems selected.";
            return;
        }

        {
            std::lock_guard<std::mutex> lk(data_mtx);
            results.clear();
            for (auto& it : items) it.state = GuiSubState::Idle;
        }

        cancel_requested.store(false);
        completed_count.store(0);
        total_count.store(static_cast<int>(to_run.size()));
        running_job.store(true);
        BenchOptions job_opts = opts;

        worker = std::thread([&, to_run, job_opts]() {
            bool cancelled = false;
            for (int idx : to_run) {
                if (cancel_requested.load()) {
                    cancelled = true;
                    break;
                }
                {
                    std::lock_guard<std::mutex> lk(data_mtx);
                    items[idx].state = GuiSubState::Running;
                    status_msg = "Running " + items[idx].label + "...";
                }
                auto res = items[idx].runner(job_opts);
                {
                    std::lock_guard<std::mutex> lk(data_mtx);
                    items[idx].state = GuiSubState::Done;
                    results.insert(results.end(), res.begin(), res.end());
                }
                completed_count.fetch_add(1);
            }
            {
                std::lock_guard<std::mutex> lk(data_mtx);
                status_msg = cancelled
                                 ? "Cancelled after " + std::to_string(completed_count.load()) + " benchmark(s)."
                                 : "Completed " + std::to_string(to_run.size()) + " benchmark(s).";
            }
            running_job.store(false);
        });
    };

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        ImGuiViewport* vp = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(vp->WorkPos);
        ImGui::SetNextWindowSize(vp->WorkSize);
        ImGuiWindowFlags root_flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                      ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings;

        ImGui::Begin("##sysbench_root", nullptr, root_flags);

        ImVec4 accent_col = is_dark ? ImVec4(0.35f, 0.85f, 0.95f, 1.0f) : ImVec4(0.00f, 0.45f, 0.65f, 1.0f);
        ImVec4 ok_col = is_dark ? ImVec4(0.35f, 0.90f, 0.45f, 1.0f) : ImVec4(0.05f, 0.52f, 0.18f, 1.0f);
        ImVec4 warn_col = is_dark ? ImVec4(0.95f, 0.80f, 0.25f, 1.0f) : ImVec4(0.68f, 0.42f, 0.00f, 1.0f);

        // Header Banner
        if (icon_tex != 0) {
            ImGui::Image(static_cast<ImTextureID>(static_cast<intptr_t>(icon_tex)), ImVec2(22, 22));
            ImGui::SameLine();
        }
        ImGui::TextColored(accent_col, "System Benchmark Suite");
        ImGui::SameLine();
        ImGui::TextDisabled("|  %s  |  %s (%dT)  |  %.1f GiB RAM  |  %s",
                            sys.os_name.empty() ? "Linux" : sys.os_name.c_str(),
                            sys.cpu_model.empty() ? "CPU" : sys.cpu_model.c_str(),
                            sys.logical_cpus,
                            sys.total_ram_gb,
                            sys.gpu_name.empty() ? "No CUDA GPU" : sys.gpu_name.c_str());

        ImGui::Separator();

        // Top Controls
        bool busy = running_job.load();
        if (busy) {
            if (ImGui::Button("Cancel", ImVec2(110, 0))) {
                cancel_requested.store(true);
                std::lock_guard<std::mutex> lk(data_mtx);
                status_msg = "Cancelling after current subsystem...";
            }
        } else {
            if (ImGui::Button("Run Selected", ImVec2(110, 0))) {
                start_job(-1);
            }
        }
        ImGui::SameLine();
        if (busy) ImGui::BeginDisabled();
        if (ImGui::Button("All")) {
            for (auto& it : items) it.selected = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("None")) {
            for (auto& it : items) it.selected = false;
        }
        ImGui::SameLine();
        if (ImGui::Checkbox("Quick", &opts.quick)) {
            save_gui_settings({theme_idx, font_px, opts.quick, live_sensors, sidebar_w, results_ratio});
        }
        ImGui::SameLine();
        if (ImGui::Checkbox("Live Sensors", &live_sensors)) {
            sensor_enabled.store(live_sensors);
            save_gui_settings({theme_idx, font_px, opts.quick, live_sensors, sidebar_w, results_ratio});
        }
        ImGui::SameLine();
        ImGui::SetNextItemWidth(130);
        if (ImGui::Combo("##theme", &theme_idx, "Theme: System\0Theme: Dark\0Theme: Light\0")) {
            is_dark = apply_gui_theme(static_cast<GuiTheme>(theme_idx));
            save_gui_settings({theme_idx, font_px, opts.quick, live_sensors, sidebar_w, results_ratio});
        }
        ImGui::SameLine();
        if (ImGui::Button("A-")) {
            font_px = std::max(11, font_px - 1);
            io.FontGlobalScale = static_cast<float>(font_px) / base_font_px;
            save_gui_settings({theme_idx, font_px, opts.quick, live_sensors, sidebar_w, results_ratio});
        }
        ImGui::SameLine();
        ImGui::Text("%dpx", font_px);
        ImGui::SameLine();
        if (ImGui::Button("A+")) {
            font_px = std::min(24, font_px + 1);
            io.FontGlobalScale = static_cast<float>(font_px) / base_font_px;
            save_gui_settings({theme_idx, font_px, opts.quick, live_sensors, sidebar_w, results_ratio});
        }
        if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_Equal)) {
            font_px = std::min(24, font_px + 1);
            io.FontGlobalScale = static_cast<float>(font_px) / base_font_px;
            save_gui_settings({theme_idx, font_px, opts.quick, live_sensors, sidebar_w, results_ratio});
        }
        if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_Minus)) {
            font_px = std::max(11, font_px - 1);
            io.FontGlobalScale = static_cast<float>(font_px) / base_font_px;
            save_gui_settings({theme_idx, font_px, opts.quick, live_sensors, sidebar_w, results_ratio});
        }
        ImGui::SameLine();
        if (ImGui::Button("Set Base")) {
            std::lock_guard<std::mutex> lk(data_mtx);
            if (!results.empty()) {
                baseline_map.clear();
                for (const auto& m : results) {
                    baseline_map[m.category + "|" + m.name] = m.value;
                }
                status_msg = "Baseline set (" + std::to_string(baseline_map.size()) + " metrics).";
            } else {
                status_msg = "Run benchmarks first to set a baseline.";
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Load Base")) {
            std::string chosen = pick_json_file_dialog();
            if (!chosen.empty()) {
                auto loaded = parse_baseline_json(chosen);
                std::lock_guard<std::mutex> lk(data_mtx);
                if (!loaded.empty()) {
                    baseline_map = std::move(loaded);
                    status_msg = "Loaded baseline (" + std::to_string(baseline_map.size()) + " metrics): " + chosen;
                } else {
                    status_msg = "No metrics found in: " + chosen;
                }
            }
        }
        if (!baseline_map.empty()) {
            ImGui::SameLine();
            if (ImGui::Button("Clear Base")) {
                baseline_map.clear();
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Copy MD")) {
            std::lock_guard<std::mutex> lk(data_mtx);
            if (results.empty()) {
                status_msg = "Nothing to copy yet. Run a benchmark first.";
            } else {
                std::ostringstream md;
                md << "### System Benchmark Results\n"
                   << "- **OS:** " << sys.os_name << " (" << sys.kernel << ")\n"
                   << "- **CPU:** " << sys.cpu_model << " (" << sys.logical_cpus << "T)\n"
                   << "- **RAM:** " << std::fixed << std::setprecision(1) << sys.total_ram_gb << " GiB\n"
                   << "- **GPU:** " << (sys.gpu_name.empty() ? "N/A" : sys.gpu_name) << "\n\n"
                   << "| Category | Metric | Value | Unit | Notes |\n"
                   << "| :--- | :--- | ---: | :--- | :--- |\n";
                for (const auto& m : results) {
                    md << "| " << m.category << " | " << m.name << " | "
                       << std::fixed << std::setprecision(2) << m.value << " | "
                       << m.unit << " | " << m.note << " |\n";
                }
                ImGui::SetClipboardText(md.str().c_str());
                status_msg = "Copied Markdown report (" + std::to_string(results.size()) + " metrics) to clipboard.";
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Export JSON")) {
            std::lock_guard<std::mutex> lk(data_mtx);
            if (results.empty()) {
                status_msg = "Nothing to export yet. Run a benchmark first.";
            } else {
                std::string fname = "sysbench_report_" + std::to_string(std::time(nullptr)) + ".json";
                std::ofstream f(fname);
                if (f) {
                    f << "{\n  \"system\": {\"os\": \"" << json_esc(sys.os_name)
                      << "\", \"cpu\": \"" << json_esc(sys.cpu_model)
                      << "\", \"ram_gib\": " << std::fixed << std::setprecision(2) << sys.total_ram_gb << "},\n";
                    f << "  \"metrics\": [\n";
                    for (size_t i = 0; i < results.size(); ++i) {
                        const auto& m = results[i];
                        f << "    {\"category\": \"" << json_esc(m.category)
                          << "\", \"name\": \"" << json_esc(m.name)
                          << "\", \"value\": " << std::fixed << std::setprecision(2) << m.value
                          << ", \"unit\": \"" << json_esc(m.unit)
                          << "\", \"note\": \"" << json_esc(m.note) << "\"}"
                          << (i + 1 < results.size() ? "," : "") << "\n";
                    }
                    f << "  ]\n}\n";
                    status_msg = "Exported JSON to " + fname;
                } else {
                    status_msg = "Failed to export " + fname;
                }
            }
        }
        if (busy) ImGui::EndDisabled();

        ImGui::SameLine();
        float exit_x = ImGui::GetWindowWidth() - 78.0f;
        if (exit_x > ImGui::GetCursorPosX()) {
            ImGui::SetCursorPosX(exit_x);
        }
        ImVec4 exit_btn = is_dark ? ImVec4(0.65f, 0.18f, 0.18f, 1.0f) : ImVec4(0.94f, 0.74f, 0.74f, 1.0f);
        ImVec4 exit_hov = is_dark ? ImVec4(0.82f, 0.24f, 0.24f, 1.0f) : ImVec4(0.92f, 0.60f, 0.60f, 1.0f);
        ImVec4 exit_act = is_dark ? ImVec4(0.52f, 0.12f, 0.12f, 1.0f) : ImVec4(0.86f, 0.48f, 0.48f, 1.0f);
        ImVec4 exit_txt = is_dark ? ImVec4(1.00f, 1.00f, 1.00f, 1.0f) : ImVec4(0.55f, 0.05f, 0.05f, 1.0f);
        ImGui::PushStyleColor(ImGuiCol_Button, exit_btn);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, exit_hov);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, exit_act);
        ImGui::PushStyleColor(ImGuiCol_Text, exit_txt);
        if (ImGui::Button("Exit", ImVec2(64, 0))) {
            glfwSetWindowShouldClose(window, GLFW_TRUE);
        }
        ImGui::PopStyleColor(4);

        // Status & Progress Bar Row
        {
            std::lock_guard<std::mutex> lk(data_mtx);
            if (busy) {
                int tot = std::max(1, total_count.load());
                float frac = static_cast<float>(completed_count.load()) / static_cast<float>(tot);
                ImGui::ProgressBar(frac, ImVec2(180, 0));
                ImGui::SameLine();
                ImGui::TextColored(warn_col, "%s", status_msg.c_str());
            } else {
                ImGui::TextColored(ok_col, "%s", status_msg.c_str());
            }
        }

        // Live Sensors Strip + Sparklines (when enabled)
        if (live_sensors) {
            std::vector<Metric> ls;
            std::vector<float> cpu_t, gpu_t, gpu_p;
            {
                std::lock_guard<std::mutex> lk(sensor_mtx);
                ls = live_sensor_data;
                cpu_t = hist_cpu_temp;
                gpu_t = hist_gpu_temp;
                gpu_p = hist_gpu_power;
            }
            if (!ls.empty()) {
                ImGui::TextColored(accent_col, "Live:");
                for (const auto& s : ls) {
                    ImGui::SameLine();
                    ImGui::Text("| %s: %.1f%s", s.name.c_str(), s.value, s.unit.c_str());
                }
                if (!cpu_t.empty()) {
                    ImGui::PlotLines("CPU C", cpu_t.data(), static_cast<int>(cpu_t.size()),
                                     0, nullptr, 20.0f, 105.0f, ImVec2(140, 26));
                }
                if (!gpu_t.empty()) {
                    if (!cpu_t.empty()) ImGui::SameLine();
                    ImGui::PlotLines("GPU C", gpu_t.data(), static_cast<int>(gpu_t.size()),
                                     0, nullptr, 20.0f, 100.0f, ImVec2(140, 26));
                }
                if (!gpu_p.empty()) {
                    if (!cpu_t.empty() || !gpu_t.empty()) ImGui::SameLine();
                    ImGui::PlotLines("GPU W", gpu_p.data(), static_cast<int>(gpu_p.size()),
                                     0, nullptr, 0.0f, 150.0f, ImVec2(140, 26));
                }
            }
        }

        ImGui::Spacing();

        // Main Split: Left Sidebar (Subsystems) + Vertical Splitter + Right Area (Results & Equipment IDs)
        float avail_w = ImGui::GetContentRegionAvail().x;
        float avail_h = ImGui::GetContentRegionAvail().y;
        float ui_scale = static_cast<float>(font_px) / 15.0f;
        sidebar_w = std::clamp(sidebar_w, 160.0f, std::max(200.0f, avail_w * 0.55f));
        ImGui::BeginChild("##left_subsystems", ImVec2(sidebar_w, avail_h), true);
        ImGui::TextColored(accent_col, "Subsystems");
        ImGui::Separator();
        for (size_t i = 0; i < items.size(); ++i) {
            ImGui::PushID(static_cast<int>(i));
            if (busy) ImGui::BeginDisabled();
            ImGui::Checkbox(items[i].label.c_str(), &items[i].selected);
            float run_x = std::clamp(sidebar_w - 95.0f * std::max(1.0f, ui_scale), 110.0f, sidebar_w - 75.0f);
            ImGui::SameLine(run_x);
            if (ImGui::SmallButton("Run")) {
                start_job(static_cast<int>(i));
            }
            if (busy) ImGui::EndDisabled();

            ImGui::SameLine(run_x + 42.0f * std::max(1.0f, ui_scale));
            GuiSubState st;
            {
                std::lock_guard<std::mutex> lk(data_mtx);
                st = items[i].state;
            }
            if (st == GuiSubState::Running) {
                ImGui::TextColored(warn_col, "RUN");
            } else if (st == GuiSubState::Done) {
                ImGui::TextColored(ok_col, "OK");
            } else {
                ImGui::TextDisabled("--");
            }
            ImGui::PopID();
        }
        ImGui::EndChild();

        ImGui::SameLine(0.0f, 2.0f);
        ImGui::InvisibleButton("##vsplit", ImVec2(6.0f, avail_h));
        if (ImGui::IsItemHovered() || ImGui::IsItemActive()) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
        }
        if (ImGui::IsItemActive()) {
            sidebar_w = std::clamp(sidebar_w + io.MouseDelta.x, 160.0f, std::max(200.0f, avail_w * 0.55f));
        }
        if (ImGui::IsItemDeactivatedAfterEdit()) {
            save_gui_settings({theme_idx, font_px, opts.quick, live_sensors, sidebar_w, results_ratio});
        }
        {
            ImVec2 p0 = ImGui::GetItemRectMin();
            ImVec2 p1 = ImGui::GetItemRectMax();
            bool active_or_hov = ImGui::IsItemHovered() || ImGui::IsItemActive();
            ImU32 line_col = active_or_hov
                                 ? ImGui::ColorConvertFloat4ToU32(accent_col)
                                 : (is_dark ? IM_COL32(70, 75, 85, 180) : IM_COL32(180, 185, 195, 200));
            float mx = 0.5f * (p0.x + p1.x);
            ImGui::GetWindowDrawList()->AddLine(ImVec2(mx, p0.y + 4.0f), ImVec2(mx, p1.y - 4.0f), line_col,
                                                active_or_hov ? 2.0f : 1.0f);
        }
        ImGui::SameLine(0.0f, 2.0f);

        ImGui::BeginChild("##right_main", ImVec2(0, avail_h), false);
        float right_h = ImGui::GetContentRegionAvail().y;
        float split_h = 6.0f;
        float usable_h = std::max(120.0f, right_h - split_h - 4.0f);
        results_ratio = std::clamp(results_ratio, 0.20f, 0.85f);
        float results_h = usable_h * results_ratio;

        // Results Pane
        ImGui::BeginChild("##results_pane", ImVec2(0, results_h), true);
        ImGui::TextColored(accent_col, "Benchmark Results");
        ImGui::SameLine(200);
        ImGui::SetNextItemWidth(220);
        ImGui::InputTextWithHint("##filter", "Filter metrics...", filter_buf, sizeof(filter_buf));
        ImGui::Separator();

        std::vector<Metric> snap;
        {
            std::lock_guard<std::mutex> lk(data_mtx);
            snap = results;
        }

        // Compute per-(category, unit) max for relative bar scaling
        std::map<std::string, double> max_by_group;
        for (const auto& m : snap) {
            std::string key = m.category + "|" + m.unit;
            max_by_group[key] = std::max(max_by_group[key], m.value);
        }

        bool show_delta = !baseline_map.empty();
        if (ImGui::BeginTable("##results_tbl", show_delta ? 7 : 6,
                              ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_RowBg |
                                  ImGuiTableFlags_ScrollY | ImGuiTableFlags_Resizable)) {
            ImGui::TableSetupScrollFreeze(0, 1);
            ImGui::TableSetupColumn("Category", ImGuiTableColumnFlags_WidthFixed, 80.0f);
            ImGui::TableSetupColumn("Metric", ImGuiTableColumnFlags_WidthFixed, 240.0f);
            ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthFixed, 95.0f);
            ImGui::TableSetupColumn("Unit", ImGuiTableColumnFlags_WidthFixed, 70.0f);
            if (show_delta) {
                ImGui::TableSetupColumn("Delta", ImGuiTableColumnFlags_WidthFixed, 75.0f);
            }
            ImGui::TableSetupColumn("Scale", ImGuiTableColumnFlags_WidthFixed, 140.0f);
            ImGui::TableSetupColumn("Notes", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableHeadersRow();

            std::string fstr(filter_buf);
            std::transform(fstr.begin(), fstr.end(), fstr.begin(), ::tolower);

            for (const auto& m : snap) {
                if (!fstr.empty()) {
                    std::string hay = m.category + " " + m.name + " " + m.note;
                    std::transform(hay.begin(), hay.end(), hay.begin(), ::tolower);
                    if (hay.find(fstr) == std::string::npos) continue;
                }

                ImGui::TableNextRow();
                ImVec4 col = metric_vec_color(m, is_dark);

                ImGui::TableSetColumnIndex(0);
                ImGui::TextColored(col, "%s", m.category.c_str());

                ImGui::TableSetColumnIndex(1);
                ImGui::TextUnformatted(m.name.c_str());

                ImGui::TableSetColumnIndex(2);
                ImGui::Text("%.2f", m.value);

                ImGui::TableSetColumnIndex(3);
                ImGui::TextDisabled("%s", m.unit.c_str());

                int col_idx = 4;
                if (show_delta) {
                    ImGui::TableSetColumnIndex(col_idx++);
                    auto bit = baseline_map.find(m.category + "|" + m.name);
                    if (bit != baseline_map.end() && bit->second > 0.0) {
                        double pct = ((m.value - bit->second) / bit->second) * 100.0;
                        ImVec4 dcol = (pct >= 0.0) ? ok_col : ImVec4(0.90f, 0.30f, 0.30f, 1.0f);
                        ImGui::TextColored(dcol, "%+.1f%%", pct);
                    } else {
                        ImGui::TextDisabled("--");
                    }
                }

                ImGui::TableSetColumnIndex(col_idx++);
                double mx = max_by_group[m.category + "|" + m.unit];
                float ratio = (mx > 0.0) ? static_cast<float>(std::clamp(m.value / mx, 0.0, 1.0)) : 0.0f;
                ImGui::PushStyleColor(ImGuiCol_PlotHistogram, col);
                ImGui::ProgressBar(ratio, ImVec2(-1, 14), "");
                ImGui::PopStyleColor();

                ImGui::TableSetColumnIndex(col_idx);
                ImGui::TextDisabled("%s", m.note.c_str());
            }
            ImGui::EndTable();
        }
        ImGui::EndChild();

        ImGui::InvisibleButton("##hsplit", ImVec2(-1.0f, split_h));
        if (ImGui::IsItemHovered() || ImGui::IsItemActive()) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
        }
        if (ImGui::IsItemActive() && usable_h > 0.0f) {
            results_ratio = std::clamp(results_ratio + (io.MouseDelta.y / usable_h), 0.20f, 0.85f);
        }
        if (ImGui::IsItemDeactivatedAfterEdit()) {
            save_gui_settings({theme_idx, font_px, opts.quick, live_sensors, sidebar_w, results_ratio});
        }
        {
            ImVec2 p0 = ImGui::GetItemRectMin();
            ImVec2 p1 = ImGui::GetItemRectMax();
            bool active_or_hov = ImGui::IsItemHovered() || ImGui::IsItemActive();
            ImU32 line_col = active_or_hov
                                 ? ImGui::ColorConvertFloat4ToU32(accent_col)
                                 : (is_dark ? IM_COL32(70, 75, 85, 180) : IM_COL32(180, 185, 195, 200));
            float my = 0.5f * (p0.y + p1.y);
            ImGui::GetWindowDrawList()->AddLine(ImVec2(p0.x + 4.0f, my), ImVec2(p1.x - 4.0f, my), line_col,
                                                active_or_hov ? 2.0f : 1.0f);
        }

        // Equipment IDs Pane
        ImGui::BeginChild("##ids_pane", ImVec2(0, 0), true);
        ImGui::TextColored(accent_col, "Equipment IDs (%zu)", sys.equipment.size());
        ImGui::Separator();
        if (ImGui::BeginTable("##ids_tbl", 3,
                              ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_RowBg |
                                  ImGuiTableFlags_ScrollY | ImGuiTableFlags_Resizable)) {
            ImGui::TableSetupScrollFreeze(0, 1);
            ImGui::TableSetupColumn("Kind", ImGuiTableColumnFlags_WidthFixed, 90.0f);
            ImGui::TableSetupColumn("Device", ImGuiTableColumnFlags_WidthFixed, 340.0f);
            ImGui::TableSetupColumn("Identifiers / Link", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableHeadersRow();

            for (const auto& e : sys.equipment) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::TextColored(equipment_vec_color(e, is_dark), "%s", e.kind.c_str());
                ImGui::TableSetColumnIndex(1);
                ImGui::TextUnformatted(e.name.c_str());
                ImGui::TableSetColumnIndex(2);
                ImGui::TextDisabled("%s", e.id.c_str());
            }
            ImGui::EndTable();
        }
        ImGui::EndChild();

        ImGui::EndChild();
        ImGui::End();

        ImGui::Render();
        int display_w = 0, display_h = 0;
        glfwGetFramebufferSize(window, &display_w, &display_h);
        glViewport(0, 0, display_w, display_h);
        if (is_dark) {
            glClearColor(0.08f, 0.09f, 0.11f, 1.0f);
        } else {
            glClearColor(0.94f, 0.95f, 0.97f, 1.0f);
        }
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window);
    }

    save_gui_settings({theme_idx, font_px, opts.quick, live_sensors, sidebar_w, results_ratio});
    sensor_stop.store(true);
    if (sensor_thread.joinable()) {
        sensor_thread.join();
    }
    if (worker.joinable()) {
        worker.join();
    }

    if (icon_tex != 0) {
        glDeleteTextures(1, &icon_tex);
    }
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}

} // namespace sysbench
