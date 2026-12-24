#include "sysbench/common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <numeric>
#include <poll.h>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#include <wayland-client.h>
#if HAVE_WAYLAND_XDG
#include "xdg-shell-client-protocol.h"
#endif

#include <X11/Xlib.h>
#include <X11/extensions/Xrandr.h>

namespace sysbench {
namespace {

struct OutputInfo {
    std::string name;
    int width = 0;
    int height = 0;
    double refresh_hz = 0.0;
};

#if HAVE_WAYLAND_XDG
struct WaylandState {
    wl_display* display = nullptr;
    wl_registry* registry = nullptr;
    wl_compositor* compositor = nullptr;
    wl_shm* shm = nullptr;
    xdg_wm_base* xdg_wm = nullptr;
    wl_surface* surface = nullptr;
    xdg_surface* xdg_surf = nullptr;
    xdg_toplevel* toplevel = nullptr;

    wl_buffer* buffer = nullptr;
    void* shm_data = nullptr;
    size_t shm_size = 0;

    bool configured = false;
    bool running = true;
    std::vector<OutputInfo> outputs;
    std::vector<Clock::time_point> frame_times;
    int target_frames = 120;
    Clock::time_point deadline;
    uint32_t frame_counter = 0;
};

int create_anon_shm(size_t size) {
    int fd = memfd_create("sysbench_wl_shm", 0);
    if (fd < 0) return -1;
    if (ftruncate(fd, static_cast<off_t>(size)) < 0) {
        close(fd);
        return -1;
    }
    return fd;
}

void output_geometry(void*, wl_output*, int32_t, int32_t, int32_t, int32_t,
                     int32_t, const char*, const char*, int32_t) {}

void output_mode(void* data, wl_output*, uint32_t flags, int32_t width,
                 int32_t height, int32_t refresh_mhz) {
    if (!(flags & WL_OUTPUT_MODE_CURRENT)) return;
    auto* st = static_cast<WaylandState*>(data);
    OutputInfo info;
    info.width = width;
    info.height = height;
    info.refresh_hz = static_cast<double>(refresh_mhz) / 1000.0;
    st->outputs.push_back(info);
}

void output_done(void*, wl_output*) {}
void output_scale(void*, wl_output*, int32_t) {}
void output_name(void* data, wl_output*, const char* name) {
    auto* st = static_cast<WaylandState*>(data);
    if (!st->outputs.empty() && st->outputs.back().name.empty()) {
        st->outputs.back().name = name ? name : "";
    }
}
void output_description(void*, wl_output*, const char*) {}

const wl_output_listener kOutputListener = {
    output_geometry,
    output_mode,
    output_done,
    output_scale,
    output_name,
    output_description,
};

void xdg_wm_ping(void*, xdg_wm_base* wm, uint32_t serial) {
    xdg_wm_base_pong(wm, serial);
}
const xdg_wm_base_listener kXdgWmListener = {xdg_wm_ping};

void xdg_surface_configure(void* data, xdg_surface* surf, uint32_t serial) {
    auto* st = static_cast<WaylandState*>(data);
    xdg_surface_ack_configure(surf, serial);
    st->configured = true;
}
const xdg_surface_listener kXdgSurfaceListener = {xdg_surface_configure};

void xdg_toplevel_configure(void*, xdg_toplevel*, int32_t, int32_t, wl_array*) {}
void xdg_toplevel_close(void* data, xdg_toplevel*) {
    static_cast<WaylandState*>(data)->running = false;
}
void xdg_toplevel_configure_bounds(void*, xdg_toplevel*, int32_t, int32_t) {}
void xdg_toplevel_wm_caps(void*, xdg_toplevel*, wl_array*) {}
const xdg_toplevel_listener kToplevelListener = {
    xdg_toplevel_configure,
    xdg_toplevel_close,
    xdg_toplevel_configure_bounds,
    xdg_toplevel_wm_caps,
};

void draw_frame(WaylandState* st);

void frame_done(void* data, wl_callback* cb, uint32_t) {
    wl_callback_destroy(cb);
    auto* st = static_cast<WaylandState*>(data);
    auto now = Clock::now();
    st->frame_times.push_back(now);
    if (static_cast<int>(st->frame_times.size()) >= st->target_frames || now >= st->deadline) {
        st->running = false;
        return;
    }
    draw_frame(st);
}

const wl_callback_listener kFrameListener = {frame_done};

void draw_frame(WaylandState* st) {
    if (!st->buffer || !st->surface) return;
    // Slight pixel change each frame so compositor actually presents it
    uint32_t* px = static_cast<uint32_t*>(st->shm_data);
    uint32_t color = 0xFF181820U + ((st->frame_counter++ & 0x3FU) << 8);
    for (size_t i = 0; i < st->shm_size / 4; ++i) px[i] = color;

    wl_callback* cb = wl_surface_frame(st->surface);
    wl_callback_add_listener(cb, &kFrameListener, st);
    wl_surface_attach(st->surface, st->buffer, 0, 0);
    wl_surface_damage_buffer(st->surface, 0, 0, 128, 128);
    wl_surface_commit(st->surface);
}

void registry_global(void* data, wl_registry* reg, uint32_t name,
                     const char* iface, uint32_t version) {
    auto* st = static_cast<WaylandState*>(data);
    if (std::strcmp(iface, wl_compositor_interface.name) == 0) {
        st->compositor = static_cast<wl_compositor*>(
            wl_registry_bind(reg, name, &wl_compositor_interface, std::min(version, 4U)));
    } else if (std::strcmp(iface, wl_shm_interface.name) == 0) {
        st->shm = static_cast<wl_shm*>(
            wl_registry_bind(reg, name, &wl_shm_interface, 1));
    } else if (std::strcmp(iface, xdg_wm_base_interface.name) == 0) {
        st->xdg_wm = static_cast<xdg_wm_base*>(
            wl_registry_bind(reg, name, &xdg_wm_base_interface, 1));
        xdg_wm_base_add_listener(st->xdg_wm, &kXdgWmListener, st);
    } else if (std::strcmp(iface, wl_output_interface.name) == 0) {
        wl_output* out = static_cast<wl_output*>(
            wl_registry_bind(reg, name, &wl_output_interface, std::min(version, 4U)));
        wl_output_add_listener(out, &kOutputListener, st);
    }
}
void registry_remove(void*, wl_registry*, uint32_t) {}
const wl_registry_listener kRegistryListener = {registry_global, registry_remove};

bool run_wayland_refresh_bench(const BenchOptions& opts, std::vector<Metric>& out) {
    WaylandState st;
    st.display = wl_display_connect(nullptr);
    if (!st.display) return false;

    st.registry = wl_display_get_registry(st.display);
    wl_registry_add_listener(st.registry, &kRegistryListener, &st);
    wl_display_roundtrip(st.display);
    wl_display_roundtrip(st.display); // get wl_output mode events

    for (size_t i = 0; i < st.outputs.size(); ++i) {
        const auto& o = st.outputs[i];
        std::string label = "Reported Refresh" + (st.outputs.size() > 1 ? " #" + std::to_string(i + 1) : "");
        std::string res = std::to_string(o.width) + "x" + std::to_string(o.height) + " (Wayland)";
        out.push_back({"Display", label, o.refresh_hz, "Hz", res});
    }

    if (st.compositor && st.shm && st.xdg_wm) {
        const int w = 128, h = 128, stride = w * 4;
        st.shm_size = static_cast<size_t>(stride * h);
        int fd = create_anon_shm(st.shm_size);
        if (fd >= 0) {
            st.shm_data = mmap(nullptr, st.shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            wl_shm_pool* pool = wl_shm_create_pool(st.shm, fd, static_cast<int32_t>(st.shm_size));
            st.buffer = wl_shm_pool_create_buffer(pool, 0, w, h, stride, WL_SHM_FORMAT_XRGB8888);
            wl_shm_pool_destroy(pool);
            close(fd);

            st.surface = wl_compositor_create_surface(st.compositor);
            st.xdg_surf = xdg_wm_base_get_xdg_surface(st.xdg_wm, st.surface);
            xdg_surface_add_listener(st.xdg_surf, &kXdgSurfaceListener, &st);
            st.toplevel = xdg_surface_get_toplevel(st.xdg_surf);
            xdg_toplevel_add_listener(st.toplevel, &kToplevelListener, &st);
            xdg_toplevel_set_title(st.toplevel, "sysbench_refresh");
            wl_surface_commit(st.surface);

            // Wait for configure with timeout
            auto cfg_deadline = Clock::now() + std::chrono::milliseconds(800);
            int wl_fd = wl_display_get_fd(st.display);
            while (!st.configured && Clock::now() < cfg_deadline) {
                wl_display_dispatch_pending(st.display);
                wl_display_flush(st.display);
                pollfd pfd{wl_fd, POLLIN, 0};
                if (poll(&pfd, 1, 50) > 0) {
                    wl_display_dispatch(st.display);
                }
            }

            if (st.configured) {
                st.target_frames = opts.quick ? 90 : 180;
                st.deadline = Clock::now() + std::chrono::milliseconds(opts.quick ? 1500 : 2500);
                draw_frame(&st);
                wl_display_flush(st.display);

                while (st.running && Clock::now() < st.deadline) {
                    while (wl_display_prepare_read(st.display) != 0) {
                        wl_display_dispatch_pending(st.display);
                    }
                    wl_display_flush(st.display);
                    pollfd pfd{wl_fd, POLLIN, 0};
                    if (poll(&pfd, 1, 200) > 0) {
                        wl_display_read_events(st.display);
                        wl_display_dispatch_pending(st.display);
                    } else {
                        wl_display_cancel_read(st.display);
                    }
                }
            }

            if (st.frame_times.size() >= 10) {
                // Skip first 3 warmup frames
                std::vector<double> deltas_ms;
                for (size_t i = 4; i < st.frame_times.size(); ++i) {
                    deltas_ms.push_back(elapsed_sec(st.frame_times[i - 1], st.frame_times[i]) * 1000.0);
                }
                double total_s = elapsed_sec(st.frame_times[3], st.frame_times.back());
                double measured_hz = static_cast<double>(deltas_ms.size()) / total_s;
                double avg_ms = std::accumulate(deltas_ms.begin(), deltas_ms.end(), 0.0) / deltas_ms.size();
                std::sort(deltas_ms.begin(), deltas_ms.end());
                double p99_ms = deltas_ms[static_cast<size_t>(deltas_ms.size() * 0.99)];

                out.push_back({"Display", "Measured VSync Refresh", measured_hz, "Hz",
                               std::to_string(deltas_ms.size()) + " frames (Wayland)"});
                out.push_back({"Display", "Frame Time (Avg)", avg_ms, "ms", ""});
                out.push_back({"Display", "Frame Time (P99)", p99_ms, "ms", ""});
            }

            if (st.toplevel) xdg_toplevel_destroy(st.toplevel);
            if (st.xdg_surf) xdg_surface_destroy(st.xdg_surf);
            if (st.surface) wl_surface_destroy(st.surface);
            if (st.buffer) wl_buffer_destroy(st.buffer);
            if (st.shm_data) munmap(st.shm_data, st.shm_size);
        }
    }

    if (st.xdg_wm) xdg_wm_base_destroy(st.xdg_wm);
    if (st.shm) wl_shm_destroy(st.shm);
    if (st.compositor) wl_compositor_destroy(st.compositor);
    if (st.registry) wl_registry_destroy(st.registry);
    wl_display_disconnect(st.display);
    return !out.empty();
}
#endif

bool run_x11_xrandr_query(std::vector<Metric>& out) {
    Display* dpy = XOpenDisplay(nullptr);
    if (!dpy) return false;
    Window root = DefaultRootWindow(dpy);
    XRRScreenResources* res = XRRGetScreenResourcesCurrent(dpy, root);
    if (res) {
        for (int i = 0; i < res->noutput; ++i) {
            XRROutputInfo* oi = XRRGetOutputInfo(dpy, res, res->outputs[i]);
            if (oi && oi->connection == RR_Connected && oi->crtc != None) {
                XRRCrtcInfo* ci = XRRGetCrtcInfo(dpy, res, oi->crtc);
                if (ci) {
                    for (int m = 0; m < res->nmode; ++m) {
                        if (res->modes[m].id == ci->mode) {
                            const XRRModeInfo& mi = res->modes[m];
                            double hz = 0.0;
                            if (mi.hTotal > 0 && mi.vTotal > 0) {
                                hz = static_cast<double>(mi.dotClock) /
                                     (static_cast<double>(mi.hTotal) * mi.vTotal);
                            }
                            out.push_back({"Display", "Reported Refresh (XRandR)", hz, "Hz",
                                           std::to_string(mi.width) + "x" + std::to_string(mi.height)});
                            break;
                        }
                    }
                    XRRFreeCrtcInfo(ci);
                }
            }
            if (oi) XRRFreeOutputInfo(oi);
        }
        XRRFreeScreenResources(res);
    }
    XCloseDisplay(dpy);
    return !out.empty();
}

void query_drm_sysfs(std::vector<Metric>& out) {
    DIR* dir = opendir("/sys/class/drm");
    if (!dir) return;
    struct dirent* ent;
    while ((ent = readdir(dir)) != nullptr) {
        std::string name = ent->d_name;
        if (name.find("card") != 0 || name.find('-') == std::string::npos) continue;
        std::string base = "/sys/class/drm/" + name;
        std::ifstream st_f(base + "/status");
        std::string status;
        if (st_f >> status && status == "connected") {
            std::ifstream modes_f(base + "/modes");
            std::string top_mode;
            std::getline(modes_f, top_mode);
            out.push_back({"Display", "DRM Connector (" + name + ")", 0.0, "Hz",
                           "connected, top mode: " + top_mode});
        }
    }
    closedir(dir);
}

} // namespace

std::vector<Metric> run_display_benchmark(const BenchOptions& opts) {
    std::vector<Metric> out;

#if HAVE_WAYLAND_XDG
    if (std::getenv("WAYLAND_DISPLAY")) {
        if (run_wayland_refresh_bench(opts, out)) {
            return out;
        }
    }
#endif

    if (std::getenv("DISPLAY")) {
        if (run_x11_xrandr_query(out)) {
            return out;
        }
    }

    query_drm_sysfs(out);
    if (out.empty()) {
        out.push_back({"Display", "Refresh Rate", 0.0, "Hz", "no active display session"});
    }
    return out;
}

} // namespace sysbench
