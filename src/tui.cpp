#include "sysbench/common.hpp"
#include "sysbench/curses_abi.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace sysbench {
namespace {

using namespace curses_const;

struct CursesGuard {
    curses_dyn::Api api;
    bool active = false;

    CursesGuard() {
        if (!api.init()) return;
        if (api.initscr() != nullptr) {
            active = true;
            api.cbreak();
            api.noecho();
            api.curs_set(0);
            api.keypad(*api.p_stdscr, true);
            api.wtimeout(*api.p_stdscr, 80);
            if (api.has_colors()) {
                api.start_color();
                api.use_default_colors();
                api.init_pair(1, kColorCyan, -1);
                api.init_pair(2, kColorGreen, -1);
                api.init_pair(3, kColorYellow, -1);
                api.init_pair(4, kColorRed, -1);
                api.init_pair(5, kColorMagenta, -1);
                api.init_pair(6, kColorWhite, kColorBlue);
                api.init_pair(7, kColorBlue, -1);
                api.init_pair(8, kColorWhite, -1);
            }
        }
    }
    ~CursesGuard() {
        if (active) {
            api.endwin();
        }
    }
};

int category_color(const std::string& cat) {
    if (cat == "CPU") return 1;      // Cyan
    if (cat == "RAM") return 2;      // Green
    if (cat == "SSD" || cat == "Storage" || cat == "NVMe") return 3; // Yellow
    if (cat == "GPU") return 5;      // Magenta
    if (cat == "VRAM") return 7;     // Blue
    if (cat == "Display" || cat == "System") return 4; // Red
    if (cat == "Network") return 8;  // White
    if (cat == "OS") return 1;       // Cyan
    if (cat == "Sensors") return 3;  // Yellow
    return 2;
}

int metric_color(const Metric& m) {
    if (m.name.find("iGPU") != std::string::npos || m.note.find("Radeon") != std::string::npos) {
        return (m.category == "VRAM") ? 1 : 2; // Cyan for iGPU VRAM, Green for iGPU compute
    }
    return category_color(m.category);
}

int equipment_color(const EquipmentId& e) {
    if (e.name.find("iGPU") != std::string::npos || e.name.find("Radeon") != std::string::npos) {
        return 2; // Green highlight for iGPU
    }
    return category_color(e.kind);
}

enum class SubState { Idle, Running, Done };

struct SubsystemItem {
    std::string label;
    bool selected = true;
    SubState state = SubState::Idle;
    std::vector<Metric> (*runner)(const BenchOptions&) = nullptr;
};

} // namespace

int run_tui(const SystemInfo& sys, BenchOptions opts) {
    CursesGuard cg;
    if (!cg.active) {
        std::fprintf(stderr, "Failed to initialize ncurses TUI (libncursesw.so.6 not found or initscr failed).\n");
        return 1;
    }
    auto& c = cg.api;

    std::vector<SubsystemItem> items = {
        {"CPU", opts.run_cpu, SubState::Idle, run_cpu_benchmark},
        {"RAM", opts.run_ram, SubState::Idle, run_ram_benchmark},
        {"SSD", opts.run_ssd, SubState::Idle, run_ssd_benchmark},
        {"GPU", opts.run_gpu, SubState::Idle, run_gpu_benchmark},
        {"VRAM", opts.run_vram, SubState::Idle, run_vram_benchmark},
        {"Display", opts.run_display, SubState::Idle, run_display_benchmark},
        {"Network", opts.run_net, SubState::Idle, run_net_benchmark},
        {"OS", opts.run_os, SubState::Idle, run_os_benchmark},
        {"Sensors", opts.run_sensors, SubState::Idle, run_sensors_benchmark},
    };

    int cursor = 0;
    int scroll_offset = 0;
    int ids_scroll = 0;
    int focus_pane = 0; // 0 = Subsystems, 1 = Results, 2 = Equipment IDs
    int spinner_idx = 0;
    const char spinner_chars[] = {'|', '/', '-', '\\'};

    std::mutex data_mtx;
    std::vector<Metric> results;
    std::atomic<bool> running_job{false};
    std::string status_msg = "Ready. Press [r] or [Enter] to run selected benchmarks.";
    std::thread worker;

    auto start_job = [&](bool single_only) {
        if (running_job.load()) return;
        if (worker.joinable()) worker.join();

        std::vector<int> to_run;
        for (size_t i = 0; i < items.size(); ++i) {
            if (single_only ? (static_cast<int>(i) == cursor) : items[i].selected) {
                to_run.push_back(static_cast<int>(i));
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
            scroll_offset = 0;
            for (auto& it : items) it.state = SubState::Idle;
        }

        running_job.store(true);
        BenchOptions job_opts = opts;
        worker = std::thread([&, to_run, job_opts]() {
            for (int idx : to_run) {
                {
                    std::lock_guard<std::mutex> lk(data_mtx);
                    items[idx].state = SubState::Running;
                    status_msg = "Running " + items[idx].label + " benchmark...";
                }
                auto res = items[idx].runner(job_opts);
                {
                    std::lock_guard<std::mutex> lk(data_mtx);
                    items[idx].state = SubState::Done;
                    results.insert(results.end(), res.begin(), res.end());
                }
            }
            {
                std::lock_guard<std::mutex> lk(data_mtx);
                status_msg = "Completed " + std::to_string(to_run.size()) + " benchmark(s).";
            }
            running_job.store(false);
        });
    };

    WINDOW* hdr_win = nullptr;
    WINDOW* left_win = nullptr;
    WINDOW* right_win = nullptr;
    WINDOW* ids_win = nullptr;
    WINDOW* ftr_win = nullptr;
    int last_lines = -1, last_cols = -1;

    auto rebuild_windows = [&]() {
        if (hdr_win) c.delwin(hdr_win);
        if (left_win) c.delwin(left_win);
        if (right_win) c.delwin(right_win);
        if (ids_win) c.delwin(ids_win);
        if (ftr_win) c.delwin(ftr_win);

        int h = std::max(*c.p_LINES, 20);
        int w = std::max(*c.p_COLS, 60);
        int left_w = std::min(30, std::max(24, w / 3));
        int right_w = w - left_w;
        int body_h = h - 6;
        int want_ids_h = static_cast<int>(sys.equipment.size()) + 3;
        int ids_h = std::clamp(want_ids_h, 6, std::max(6, body_h / 2));
        int top_body_h = std::max(8, body_h - ids_h);

        hdr_win = c.newwin(4, w, 0, 0);
        left_win = c.newwin(top_body_h, left_w, 4, 0);
        right_win = c.newwin(top_body_h, right_w, 4, left_w);
        ids_win = c.newwin(ids_h, w, 4 + top_body_h, 0);
        ftr_win = c.newwin(2, w, h - 2, 0);
        last_lines = *c.p_LINES;
        last_cols = *c.p_COLS;
    };

    rebuild_windows();

    bool quit = false;
    while (!quit) {
        if (*c.p_LINES != last_lines || *c.p_COLS != last_cols) {
            rebuild_windows();
        }

        // Draw Header
        c.werase(hdr_win);
        c.box(hdr_win, 0, 0);
        c.wattron(hdr_win, color_pair(1) | kAttrBold);
        c.mvwprintw(hdr_win, 1, 2, "System Benchmark Suite (C++20 / x86-64 ASM / AVX2 / CUDA PTX)");
        c.wattroff(hdr_win, color_pair(1) | kAttrBold);
        c.mvwprintw(hdr_win, 2, 2, "OS: %-34.34s | RAM: %.1f GiB | GPU: %-26.26s",
                    sys.os_name.empty() ? "Linux" : sys.os_name.c_str(),
                    sys.total_ram_gb,
                    sys.gpu_name.empty() ? "N/A" : sys.gpu_name.c_str());
        c.wrefresh(hdr_win);

        // Draw Left Pane
        c.werase(left_win);
        if (focus_pane == 0) c.wattron(left_win, color_pair(1) | kAttrBold);
        c.box(left_win, 0, 0);
        if (focus_pane == 0) c.wattroff(left_win, color_pair(1) | kAttrBold);
        c.wattron(left_win, color_pair(focus_pane == 0 ? 3 : 1) | kAttrBold);
        c.mvwprintw(left_win, 1, 2, "Subsystems");
        c.wattroff(left_win, color_pair(focus_pane == 0 ? 3 : 1) | kAttrBold);

        {
            std::lock_guard<std::mutex> lk(data_mtx);
            for (size_t i = 0; i < items.size(); ++i) {
                int y = static_cast<int>(i) + 3;
                if (y >= c.getmaxy(left_win) - 4) break;

                if (static_cast<int>(i) == cursor) {
                    c.wattron(left_win, kAttrReverse | kAttrBold);
                }
                const char* chk = items[i].selected ? "[x]" : "[ ]";
                char st_ch = ' ';
                int st_col = 0;
                if (items[i].state == SubState::Running) {
                    st_ch = spinner_chars[spinner_idx % 4];
                    st_col = 3;
                } else if (items[i].state == SubState::Done) {
                    st_ch = '*';
                    st_col = 2;
                }
                c.wattron(left_win, color_pair(category_color(items[i].label)) | kAttrBold);
                c.mvwprintw(left_win, y, 2, " %s %-10s ", chk, items[i].label.c_str());
                c.wattroff(left_win, color_pair(category_color(items[i].label)) | kAttrBold);
                if (static_cast<int>(i) == cursor) {
                    c.wattroff(left_win, kAttrReverse | kAttrBold);
                }
                if (st_col > 0) {
                    c.wattron(left_win, color_pair(st_col) | kAttrBold);
                    c.mvwprintw(left_win, y, 18, "%c", st_ch);
                    c.wattroff(left_win, color_pair(st_col) | kAttrBold);
                }
            }

            int mode_y = std::min(c.getmaxy(left_win) - 3, static_cast<int>(items.size()) + 4);
            c.mvwprintw(left_win, mode_y, 2, "Mode [m]: %s", opts.quick ? "Quick" : "Full ");
        }
        c.wrefresh(left_win);

        // Draw Right Pane (Results)
        c.werase(right_win);
        if (focus_pane == 1) c.wattron(right_win, color_pair(1) | kAttrBold);
        c.box(right_win, 0, 0);
        if (focus_pane == 1) c.wattroff(right_win, color_pair(1) | kAttrBold);

        int max_rows = std::max(1, c.getmaxy(right_win) - 5);
        int rw = c.getmaxx(right_win);
        {
            std::lock_guard<std::mutex> lk(data_mtx);
            // Build display rows with a blank spacer row between different test categories
            struct DisplayRow {
                bool is_spacer = false;
                const Metric* metric = nullptr;
            };
            std::vector<DisplayRow> rows;
            std::string prev_cat;
            for (const auto& m : results) {
                if (!prev_cat.empty() && m.category != prev_cat) {
                    rows.push_back({true, nullptr});
                }
                rows.push_back({false, &m});
                prev_cat = m.category;
            }

            int total = static_cast<int>(rows.size());
            if (scroll_offset > std::max(0, total - max_rows)) {
                scroll_offset = std::max(0, total - max_rows);
            }

            c.wattron(right_win, color_pair(focus_pane == 1 ? 3 : 1) | kAttrBold);
            if (total > 0) {
                int end_row = std::min(total, scroll_offset + max_rows);
                c.mvwprintw(right_win, 1, 2, "Results [%d-%d/%d]", scroll_offset + 1, end_row, total);
            } else {
                c.mvwprintw(right_win, 1, 2, "Results");
            }
            c.wattroff(right_win, color_pair(focus_pane == 1 ? 3 : 1) | kAttrBold);

            c.mvwprintw(right_win, 2, 2, "%-8s %-24s %9s %-6s  %-14s %s",
                        "Group", "Metric", "Value", "Unit", "Scale", "Note");
            c.mvwhline(right_win, 3, 1, 0, rw - 2);

            // Compute max value per (category, unit) for relative bar scaling
            auto unit_max = [&](const std::string& cat, const std::string& unit) -> double {
                double mx = 0.0;
                for (const auto& m : results) {
                    if (m.category == cat && m.unit == unit && m.value > mx) {
                        mx = m.value;
                    }
                }
                return mx > 0.0 ? mx : 1.0;
            };

            for (int r = 0; r < max_rows && (r + scroll_offset) < total; ++r) {
                const auto& row = rows[r + scroll_offset];
                if (row.is_spacer) continue;
                const auto& m = *row.metric;
                int y = 4 + r;
                if (y >= c.getmaxy(right_win) - 1) break;
                int cat_col = metric_color(m);
                c.wattron(right_win, color_pair(cat_col) | kAttrBold);
                c.mvwprintw(right_win, y, 2, "%-8.8s", m.category.c_str());
                c.wattroff(right_win, color_pair(cat_col) | kAttrBold);
                c.mvwprintw(right_win, y, 11, "%-24.24s ", m.name.c_str());
                c.wattron(right_win, color_pair(cat_col) | kAttrBold);
                c.mvwprintw(right_win, y, 36, "%9.2f", m.value);
                c.wattroff(right_win, color_pair(cat_col) | kAttrBold);
                c.mvwprintw(right_win, y, 46, " %-6.6s", m.unit.c_str());

                if (rw >= 70) {
                    const int bar_w = 12;
                    double frac = std::clamp(m.value / unit_max(m.category, m.unit), 0.0, 1.0);
                    int filled = (m.value > 0.0) ? std::max(1, static_cast<int>(frac * bar_w + 0.5)) : 0;
                    std::string bar_fill(filled, '#');
                    std::string bar_empty(bar_w - filled, '.');
                    c.mvwprintw(right_win, y, 55, "[");
                    c.wattron(right_win, color_pair(cat_col) | kAttrBold);
                    c.mvwprintw(right_win, y, 56, "%s", bar_fill.c_str());
                    c.wattroff(right_win, color_pair(cat_col) | kAttrBold);
                    c.mvwprintw(right_win, y, 56 + filled, "%s]", bar_empty.c_str());

                    if (!m.note.empty() && rw > 71) {
                        int avail = rw - 71;
                        c.mvwprintw(right_win, y, 70, "%.*s", avail, m.note.c_str());
                    }
                } else if (!m.note.empty() && rw > 56) {
                    int avail = rw - 56;
                    c.mvwprintw(right_win, y, 55, "%.*s", avail, m.note.c_str());
                }
            }
        }
        c.wrefresh(right_win);

        // Draw Dedicated Equipment IDs Window
        c.werase(ids_win);
        if (focus_pane == 2) c.wattron(ids_win, color_pair(1) | kAttrBold);
        c.box(ids_win, 0, 0);
        if (focus_pane == 2) c.wattroff(ids_win, color_pair(1) | kAttrBold);

        int ids_max_rows = std::max(1, c.getmaxy(ids_win) - 3);
        int iw = c.getmaxx(ids_win);
        int ids_total = static_cast<int>(sys.equipment.size());
        if (ids_scroll > std::max(0, ids_total - ids_max_rows)) {
            ids_scroll = std::max(0, ids_total - ids_max_rows);
        }
        c.wattron(ids_win, color_pair(focus_pane == 2 ? 3 : 1) | kAttrBold);
        if (ids_total > ids_max_rows) {
            int end_id = std::min(ids_total, ids_scroll + ids_max_rows);
            c.mvwprintw(ids_win, 1, 2, "Equipment IDs [%d-%d/%d]", ids_scroll + 1, end_id, ids_total);
        } else {
            c.mvwprintw(ids_win, 1, 2, "Equipment IDs");
        }
        c.wattroff(ids_win, color_pair(focus_pane == 2 ? 3 : 1) | kAttrBold);
        for (int r = 0; r < ids_max_rows && (r + ids_scroll) < ids_total; ++r) {
            const auto& e = sys.equipment[r + ids_scroll];
            int y = 2 + r;
            if (y >= c.getmaxy(ids_win) - 1) break;
            int col = equipment_color(e);
            c.wattron(ids_win, color_pair(col) | kAttrBold);
            c.mvwprintw(ids_win, y, 2, "%-9.9s", e.kind.c_str());
            c.wattroff(ids_win, color_pair(col) | kAttrBold);
            c.mvwprintw(ids_win, y, 12, "%-36.36s ", e.name.c_str());
            if (iw > 50) {
                int avail = iw - 50;
                c.mvwprintw(ids_win, y, 49, "%.*s", avail, e.id.c_str());
            }
        }
        c.wrefresh(ids_win);

        // Draw Footer
        c.werase(ftr_win);
        {
            std::lock_guard<std::mutex> lk(data_mtx);
            c.wattron(ftr_win, color_pair(running_job.load() ? 3 : 2));
            c.mvwprintw(ftr_win, 0, 1, "Status: %s", status_msg.c_str());
            c.wattroff(ftr_win, color_pair(running_job.load() ? 3 : 2));
        }
        c.mvwprintw(ftr_win, 1, 1,
                    "[Tab] Focus  [Up/Dn] Move/Scroll  [Space] Toggle  [r] Run  [e] Export JSON  [q] Quit");
        c.wrefresh(ftr_win);

        if (running_job.load()) {
            ++spinner_idx;
        }

        int ch = c.wgetch(*c.p_stdscr);
        if (ch == -1) continue;

        switch (ch) {
        case 'q':
        case 'Q':
            quit = true;
            break;
        case '\t':
            focus_pane = (focus_pane + 1) % 3;
            break;
        case kKeyUp:
        case 'k':
            if (focus_pane == 0) {
                cursor = (cursor - 1 + static_cast<int>(items.size())) % static_cast<int>(items.size());
            } else if (focus_pane == 1) {
                scroll_offset = std::max(0, scroll_offset - 1);
            } else {
                ids_scroll = std::max(0, ids_scroll - 1);
            }
            break;
        case kKeyDown:
        case 'j':
            if (focus_pane == 0) {
                cursor = (cursor + 1) % static_cast<int>(items.size());
            } else if (focus_pane == 1) {
                ++scroll_offset;
            } else {
                ++ids_scroll;
            }
            break;
        case ' ':
            if (!running_job.load()) {
                items[cursor].selected = !items[cursor].selected;
            }
            break;
        case 'a':
        case 'A':
            if (!running_job.load()) {
                bool any_off = std::any_of(items.begin(), items.end(),
                                           [](const SubsystemItem& it) { return !it.selected; });
                for (auto& it : items) it.selected = any_off;
            }
            break;
        case 'm':
        case 'M':
            if (!running_job.load()) {
                opts.quick = !opts.quick;
            }
            break;
        case 'r':
        case 'R':
        case '\n':
        case '\r':
            start_job(false);
            break;
        case 's':
        case 'S':
            start_job(true);
            break;
        case 'e':
        case 'E':
            if (!running_job.load()) {
                std::lock_guard<std::mutex> lk(data_mtx);
                if (results.empty()) {
                    status_msg = "Nothing to export yet. Run a benchmark first.";
                } else {
                    std::string fname = "sysbench_report_" + std::to_string(std::time(nullptr)) + ".json";
                    std::ofstream f(fname);
                    if (f) {
                        auto esc = [](const std::string& s) {
                            std::string out;
                            for (char ch : s) {
                                if (ch == '"') out += "\\\"";
                                else if (ch == '\\') out += "\\\\";
                                else out += ch;
                            }
                            return out;
                        };
                        f << "{\n  \"system\": {\"os\": \"" << esc(sys.os_name)
                          << "\", \"cpu\": \"" << esc(sys.cpu_model)
                          << "\", \"ram_gib\": " << std::fixed << std::setprecision(2) << sys.total_ram_gb << "},\n";
                        f << "  \"metrics\": [\n";
                        for (size_t i = 0; i < results.size(); ++i) {
                            const auto& m = results[i];
                            f << "    {\"category\": \"" << esc(m.category)
                              << "\", \"name\": \"" << esc(m.name)
                              << "\", \"value\": " << std::fixed << std::setprecision(2) << m.value
                              << ", \"unit\": \"" << esc(m.unit)
                              << "\", \"note\": \"" << esc(m.note) << "\"}"
                              << (i + 1 < results.size() ? "," : "") << "\n";
                        }
                        f << "  ]\n}\n";
                        status_msg = "Exported JSON to " + fname;
                    } else {
                        status_msg = "Failed to export " + fname;
                    }
                }
            }
            break;
        case '[':
            ids_scroll = std::max(0, ids_scroll - 1);
            break;
        case ']':
            ++ids_scroll;
            break;
        case kKeyNpage:
        case 'd':
            scroll_offset += 5;
            break;
        case kKeyPpage:
        case 'u':
            scroll_offset = std::max(0, scroll_offset - 5);
            break;
        case kKeyResize:
            rebuild_windows();
            break;
        default:
            break;
        }
    }

    if (worker.joinable()) {
        worker.join();
    }
    if (hdr_win) c.delwin(hdr_win);
    if (left_win) c.delwin(left_win);
    if (right_win) c.delwin(right_win);
    if (ids_win) c.delwin(ids_win);
    if (ftr_win) c.delwin(ftr_win);
    return 0;
}

} // namespace sysbench
