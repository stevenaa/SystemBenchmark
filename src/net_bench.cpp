#include "sysbench/common.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace sysbench {
namespace {

struct FdGuard {
    int fd = -1;
    explicit FdGuard(int f = -1) : fd(f) {}
    ~FdGuard() {
        if (fd >= 0) close(fd);
    }
    FdGuard(const FdGuard&) = delete;
    FdGuard& operator=(const FdGuard&) = delete;
};

int create_tcp_listener(uint16_t port, uint16_t* out_port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int opt = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);

    if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        close(fd);
        return -1;
    }
    if (listen(fd, 16) < 0) {
        close(fd);
        return -1;
    }
    if (out_port) {
        socklen_t len = sizeof(addr);
        if (getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
            *out_port = ntohs(addr.sin_port);
        }
    }
    return fd;
}

int connect_tcp_loopback(uint16_t port, bool nodelay) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    if (nodelay) {
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);
    if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        close(fd);
        return -1;
    }
    return fd;
}

double bench_tcp_throughput(int streams, double duration_sec) {
    uint16_t port = 0;
    FdGuard listener(create_tcp_listener(0, &port));
    if (listener.fd < 0) return 0.0;

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> total_rx{0};
    std::vector<std::thread> srv_threads;

    std::thread acceptor([&]() {
        for (int i = 0; i < streams; ++i) {
            int cfd = accept(listener.fd, nullptr, nullptr);
            if (cfd < 0) continue;
            srv_threads.emplace_back([&, cfd]() {
                FdGuard cg(cfd);
                std::vector<char> buf(256 * 1024);
                uint64_t rx = 0;
                while (true) {
                    ssize_t n = recv(cfd, buf.data(), buf.size(), 0);
                    if (n <= 0) break;
                    rx += static_cast<uint64_t>(n);
                }
                total_rx.fetch_add(rx, std::memory_order_relaxed);
            });
        }
    });

    std::vector<std::thread> cli_threads;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};

    for (int i = 0; i < streams; ++i) {
        cli_threads.emplace_back([&, i]() {
            FdGuard sfd(connect_tcp_loopback(port, false));
            if (sfd.fd < 0) return;
            std::vector<char> buf(256 * 1024, static_cast<char>(0x5A + i));
            ready.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {
            }
            while (!stop.load(std::memory_order_relaxed)) {
                size_t sent = 0;
                while (sent < buf.size()) {
                    ssize_t n = send(sfd.fd, buf.data() + sent, buf.size() - sent, MSG_NOSIGNAL);
                    if (n <= 0) break;
                    sent += static_cast<size_t>(n);
                }
            }
            shutdown(sfd.fd, SHUT_WR);
        });
    }

    while (ready.load(std::memory_order_acquire) < streams) {
        std::this_thread::yield();
    }

    auto t0 = Clock::now();
    go.store(true, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::duration<double>(duration_sec));
    stop.store(true, std::memory_order_release);

    for (auto& t : cli_threads) t.join();
    acceptor.join();
    for (auto& t : srv_threads) t.join();
    auto t1 = Clock::now();

    double sec = elapsed_sec(t0, t1);
    return (static_cast<double>(total_rx.load()) * 8.0) / (sec * 1e9);
}

double bench_tcp_rtt_us(int iterations) {
    uint16_t port = 0;
    FdGuard listener(create_tcp_listener(0, &port));
    if (listener.fd < 0) return 0.0;

    std::thread server([&]() {
        FdGuard cfd(accept(listener.fd, nullptr, nullptr));
        if (cfd.fd < 0) return;
        int one = 1;
        setsockopt(cfd.fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        char buf[64];
        while (true) {
            ssize_t n = recv(cfd.fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            if (send(cfd.fd, buf, static_cast<size_t>(n), MSG_NOSIGNAL) <= 0) break;
        }
    });

    FdGuard cli(connect_tcp_loopback(port, true));
    if (cli.fd < 0) {
        server.join();
        return 0.0;
    }

    char payload[64] = {};
    char reply[64] = {};
    // Warmup
    for (int i = 0; i < 200; ++i) {
        if (send(cli.fd, payload, sizeof(payload), MSG_NOSIGNAL) != sizeof(payload)) break;
        if (recv(cli.fd, reply, sizeof(reply), MSG_WAITALL) != sizeof(reply)) break;
    }

    auto t0 = Clock::now();
    for (int i = 0; i < iterations; ++i) {
        if (send(cli.fd, payload, sizeof(payload), MSG_NOSIGNAL) != sizeof(payload)) break;
        if (recv(cli.fd, reply, sizeof(reply), MSG_WAITALL) != sizeof(reply)) break;
    }
    auto t1 = Clock::now();
    shutdown(cli.fd, SHUT_RDWR);
    server.join();

    return (elapsed_sec(t0, t1) * 1e6) / static_cast<double>(iterations);
}

double bench_udp_throughput(double duration_sec) {
    FdGuard srv(socket(AF_INET, SOCK_DGRAM, 0));
    FdGuard cli(socket(AF_INET, SOCK_DGRAM, 0));
    if (srv.fd < 0 || cli.fd < 0) return 0.0;

    int rcvbuf = 4 * 1024 * 1024;
    setsockopt(srv.fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (bind(srv.fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) return 0.0;
    socklen_t len = sizeof(addr);
    getsockname(srv.fd, reinterpret_cast<sockaddr*>(&addr), &len);

    // Non-blocking recv with poll timeout
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> rx_bytes{0};
    std::thread rx_thread([&]() {
        std::vector<char> buf(65536);
        pollfd pfd{srv.fd, POLLIN, 0};
        while (!stop.load(std::memory_order_relaxed)) {
            int pr = poll(&pfd, 1, 50);
            if (pr > 0 && (pfd.revents & POLLIN)) {
                while (true) {
                    ssize_t n = recv(srv.fd, buf.data(), buf.size(), MSG_DONTWAIT);
                    if (n <= 0) break;
                    rx_bytes.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
                }
            }
        }
    });

    std::vector<char> pkt(1472, 0x3C);
    auto t0 = Clock::now();
    while (elapsed_sec(t0, Clock::now()) < duration_sec) {
        sendto(cli.fd, pkt.data(), pkt.size(), 0,
               reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    }
    auto t1 = Clock::now();
    stop.store(true, std::memory_order_release);
    rx_thread.join();

    double sec = elapsed_sec(t0, t1);
    return (static_cast<double>(rx_bytes.load()) * 8.0) / (sec * 1e9);
}

double bench_external_tcp_rtt_ms(const char* ip, uint16_t port, bool* ok) {
    *ok = false;
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return 0.0;

    int flags = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, flags | O_NONBLOCK);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (inet_pton(AF_INET, ip, &addr.sin_addr) != 1) {
        close(fd);
        return 0.0;
    }

    auto t0 = Clock::now();
    int rc = connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    if (rc == 0) {
        auto t1 = Clock::now();
        close(fd);
        *ok = true;
        return elapsed_sec(t0, t1) * 1000.0;
    }
    if (errno != EINPROGRESS) {
        close(fd);
        return 0.0;
    }

    pollfd pfd{fd, POLLOUT, 0};
    int pr = poll(&pfd, 1, 1500);
    auto t1 = Clock::now();
    if (pr > 0) {
        int err = 0;
        socklen_t elen = sizeof(err);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &elen) == 0 && err == 0) {
            *ok = true;
        }
    }
    close(fd);
    return elapsed_sec(t0, t1) * 1000.0;
}

} // namespace

std::vector<Metric> run_net_benchmark(const BenchOptions& opts) {
    std::vector<Metric> out;
    const double dur = opts.quick ? 0.6 : 1.5;

    // 1. Loopback TCP 1-stream
    double gbps_1 = bench_tcp_throughput(1, dur);
    out.push_back({"Network", "Loopback TCP (1 stream)", gbps_1, "Gbps", "127.0.0.1"});

    // 2. Loopback TCP 4-stream
    double gbps_4 = bench_tcp_throughput(4, dur);
    out.push_back({"Network", "Loopback TCP (4 streams)", gbps_4, "Gbps", "127.0.0.1"});

    // 3. Loopback UDP 1472B datagrams
    double udp_gbps = bench_udp_throughput(dur);
    out.push_back({"Network", "Loopback UDP (1472B)", udp_gbps, "Gbps", "127.0.0.1"});

    // 4. Loopback TCP Ping-Pong RTT
    double rtt_us = bench_tcp_rtt_us(opts.quick ? 3000 : 10000);
    out.push_back({"Network", "Loopback TCP RTT", rtt_us, "us", "64B TCP_NODELAY"});

    // 5. External WAN TCP Connect RTT (1.1.1.1:443)
    bool wan_ok = false;
    double wan_ms = bench_external_tcp_rtt_ms("1.1.1.1", 443, &wan_ok);
    if (wan_ok) {
        out.push_back({"Network", "WAN TCP Connect (1.1.1.1:443)", wan_ms, "ms", "reachable"});
    } else {
        out.push_back({"Network", "WAN TCP Connect (1.1.1.1:443)", 0.0, "ms", "offline/sandboxed"});
    }

    return out;
}

} // namespace sysbench
