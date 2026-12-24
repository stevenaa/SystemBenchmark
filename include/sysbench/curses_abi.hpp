#pragma once

#include <cstdint>
#include <dlfcn.h>
#include <type_traits>

struct WINDOW;

namespace sysbench::curses_const {
constexpr int kColorBlack = 0;
constexpr int kColorRed = 1;
constexpr int kColorGreen = 2;
constexpr int kColorYellow = 3;
constexpr int kColorBlue = 4;
constexpr int kColorMagenta = 5;
constexpr int kColorCyan = 6;
constexpr int kColorWhite = 7;

constexpr int kAttrBold = (1 << 21);
constexpr int kAttrReverse = (1 << 18);
constexpr int kAttrDim = (1 << 20);

inline int color_pair(int n) {
    return (n << 8);
}

constexpr int kKeyDown = 0402;
constexpr int kKeyUp = 0403;
constexpr int kKeyLeft = 0404;
constexpr int kKeyRight = 0405;
constexpr int kKeyNpage = 0522;
constexpr int kKeyPpage = 0523;
constexpr int kKeyResize = 0632;
} // namespace sysbench::curses_const

namespace sysbench::curses_dyn {

struct Api {
    void* handle = nullptr;
    void* tinfo_handle = nullptr;
    bool loaded = false;

    WINDOW** p_stdscr = nullptr;
    int* p_LINES = nullptr;
    int* p_COLS = nullptr;

    WINDOW* (*initscr)() = nullptr;
    int (*endwin)() = nullptr;
    int (*cbreak)() = nullptr;
    int (*noecho)() = nullptr;
    int (*curs_set)(int) = nullptr;
    int (*keypad)(WINDOW*, bool) = nullptr;
    void (*wtimeout)(WINDOW*, int) = nullptr;
    int (*start_color)() = nullptr;
    int (*use_default_colors)() = nullptr;
    bool (*has_colors)() = nullptr;
    int (*init_pair)(short, short, short) = nullptr;
    WINDOW* (*newwin)(int, int, int, int) = nullptr;
    int (*delwin)(WINDOW*) = nullptr;
    int (*wrefresh)(WINDOW*) = nullptr;
    int (*werase)(WINDOW*) = nullptr;
    int (*box)(WINDOW*, unsigned int, unsigned int) = nullptr;
    int (*mvwprintw)(WINDOW*, int, int, const char*, ...) = nullptr;
    int (*mvwhline)(WINDOW*, int, int, unsigned int, int) = nullptr;
    int (*wattron)(WINDOW*, int) = nullptr;
    int (*wattroff)(WINDOW*, int) = nullptr;
    int (*wgetch)(WINDOW*) = nullptr;
    int (*getmaxx)(const WINDOW*) = nullptr;
    int (*getmaxy)(const WINDOW*) = nullptr;

    bool init() {
        if (loaded) return handle != nullptr;
        loaded = true;

        // Preload tinfo if present (Debian/Freedesktop uses libtinfow.so.6, Fedora uses libtinfo.so.6)
        tinfo_handle = dlopen("libtinfow.so.6", RTLD_LAZY | RTLD_GLOBAL);
        if (!tinfo_handle) tinfo_handle = dlopen("libtinfo.so.6", RTLD_LAZY | RTLD_GLOBAL);

        handle = dlopen("libncursesw.so.6", RTLD_LAZY | RTLD_GLOBAL);
        if (!handle) handle = dlopen("libncursesw.so", RTLD_LAZY | RTLD_GLOBAL);
        if (!handle) handle = dlopen("libncurses.so.6", RTLD_LAZY | RTLD_GLOBAL);
        if (!handle) return false;

        auto load = [&](auto& fn, const char* sym) -> bool {
            void* s = dlsym(handle, sym);
            if (!s && tinfo_handle) s = dlsym(tinfo_handle, sym);
            if (!s) s = dlsym(RTLD_DEFAULT, sym);
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(s);
            return fn != nullptr;
        };

        bool ok =
            load(p_stdscr, "stdscr") &&
            load(p_LINES, "LINES") &&
            load(p_COLS, "COLS") &&
            load(initscr, "initscr") &&
            load(endwin, "endwin") &&
            load(cbreak, "cbreak") &&
            load(noecho, "noecho") &&
            load(curs_set, "curs_set") &&
            load(keypad, "keypad") &&
            load(wtimeout, "wtimeout") &&
            load(start_color, "start_color") &&
            load(use_default_colors, "use_default_colors") &&
            load(has_colors, "has_colors") &&
            load(init_pair, "init_pair") &&
            load(newwin, "newwin") &&
            load(delwin, "delwin") &&
            load(wrefresh, "wrefresh") &&
            load(werase, "werase") &&
            load(box, "box") &&
            load(mvwprintw, "mvwprintw") &&
            load(mvwhline, "mvwhline") &&
            load(wattron, "wattron") &&
            load(wattroff, "wattroff") &&
            load(wgetch, "wgetch") &&
            load(getmaxx, "getmaxx") &&
            load(getmaxy, "getmaxy");

        if (!ok) {
            dlclose(handle);
            handle = nullptr;
            return false;
        }
        return true;
    }
};

} // namespace sysbench::curses_dyn
