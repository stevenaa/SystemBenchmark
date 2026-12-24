#include "sysbench/common.hpp"

#include <atomic>
#include <cstdint>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace sysbench {
namespace {

void pin_thread(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set);
}

} // namespace

std::vector<Metric> run_os_benchmark(const BenchOptions& opts) {
    std::vector<Metric> out;

    // 1. Raw Syscall Latency (SYS_getpid bypasses glibc vdso/cache)
    {
        const uint64_t iters = opts.quick ? 500'000ULL : 2'000'000ULL;
        volatile long sink = 0;
        for (int w = 0; w < 10000; ++w) sink ^= syscall(SYS_getpid);

        auto t0 = Clock::now();
        for (uint64_t i = 0; i < iters; ++i) {
            sink ^= syscall(SYS_getpid);
        }
        auto t1 = Clock::now();
        (void)sink;
        double ns = (elapsed_sec(t0, t1) * 1e9) / static_cast<double>(iters);
        out.push_back({"OS", "Syscall (getpid)", ns, "ns", "raw syscall"});
    }

    // 2. Context Switch Latency (pipe ping-pong between two pinned threads)
    {
        int p2c[2], c2p[2];
        if (pipe(p2c) == 0 && pipe(c2p) == 0) {
            const uint64_t rounds = opts.quick ? 20'000ULL : 100'000ULL;
            int ncpu = static_cast<int>(std::thread::hardware_concurrency());
            int cpu_a = 0;
            int cpu_b = (ncpu >= 2) ? 1 : 0;

            std::atomic<bool> ready{false};
            std::thread peer([&]() {
                pin_thread(cpu_b);
                ready.store(true, std::memory_order_release);
                char b = 0;
                for (uint64_t i = 0; i < rounds; ++i) {
                    if (read(p2c[0], &b, 1) != 1) break;
                    if (write(c2p[1], &b, 1) != 1) break;
                }
            });

            pin_thread(cpu_a);
            while (!ready.load(std::memory_order_acquire)) {}
            char b = 1;
            auto t0 = Clock::now();
            for (uint64_t i = 0; i < rounds; ++i) {
                if (write(p2c[1], &b, 1) != 1) break;
                if (read(c2p[0], &b, 1) != 1) break;
            }
            auto t1 = Clock::now();
            peer.join();

            close(p2c[0]); close(p2c[1]);
            close(c2p[0]); close(c2p[1]);

            double us = (elapsed_sec(t0, t1) * 1e6) / static_cast<double>(rounds * 2);
            out.push_back({"OS", "Context Switch (pipe)", us, "us", "one-way RTT/2"});
        }
    }

    // 3. Demand Page Fault + mmap/munmap Throughput (4 KiB pages)
    {
        const size_t page_sz = 4096;
        const size_t num_pages = opts.quick ? 16384 : 65536; // 64 MiB or 256 MiB
        const size_t bytes = num_pages * page_sz;
        const int passes = opts.quick ? 2 : 4;

        volatile uint8_t sink = 0;
        auto t0 = Clock::now();
        for (int p = 0; p < passes; ++p) {
            void* mem = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mem == MAP_FAILED) break;
#ifdef MADV_NOHUGEPAGE
            madvise(mem, bytes, MADV_NOHUGEPAGE);
#endif
            volatile uint8_t* ptr = static_cast<volatile uint8_t*>(mem);
            for (size_t i = 0; i < num_pages; ++i) {
                ptr[i * page_sz] = static_cast<uint8_t>(i);
            }
            sink ^= ptr[0];
            munmap(mem, bytes);
        }
        auto t1 = Clock::now();
        (void)sink;
        double sec = elapsed_sec(t0, t1);
        double kpages_s = (static_cast<double>(num_pages) * passes / 1000.0) / sec;
        double us_per_page = (sec * 1e6) / (static_cast<double>(num_pages) * passes);
        char note[64];
        std::snprintf(note, sizeof(note), "%.2f us/page (4K)", us_per_page);
        out.push_back({"OS", "Page Fault (4K mmap)", kpages_s, "K pg/s", note});
    }

    return out;
}

} // namespace sysbench
