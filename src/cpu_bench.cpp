#include "sysbench/common.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <immintrin.h>
#include <numeric>
#include <pthread.h>
#include <random>
#include <sched.h>
#include <thread>
#include <vector>

namespace sysbench {
namespace {

// Tight x86-64 inline assembly integer ILP loop:
// 8 independent dependency chains * 3 ops (add, xor, imul) = 24 integer ops per iteration.
__attribute__((noinline))
uint64_t asm_int_ilp_kernel(uint64_t iterations) {
#if defined(__x86_64__) || defined(_M_X64)
    uint64_t r0 = 1, r1 = 2, r2 = 3, r3 = 4;
    uint64_t r4 = 5, r5 = 6, r6 = 7, r7 = 8;
    uint64_t cnt = iterations;
    asm volatile(
        ".p2align 4\n"
        "1:\n"
        "addq $3, %[r0]\n"
        "addq $5, %[r1]\n"
        "addq $7, %[r2]\n"
        "addq $11, %[r3]\n"
        "xorq $0x5a5a, %[r4]\n"
        "xorq $0xa5a5, %[r5]\n"
        "addq $13, %[r6]\n"
        "addq $17, %[r7]\n"
        "imulq $3, %[r0], %[r0]\n"
        "imulq $5, %[r1], %[r1]\n"
        "imulq $7, %[r2], %[r2]\n"
        "imulq $11, %[r3], %[r3]\n"
        "addq $19, %[r4]\n"
        "addq $23, %[r5]\n"
        "imulq $13, %[r6], %[r6]\n"
        "imulq $17, %[r7], %[r7]\n"
        "xorq %[r1], %[r0]\n"
        "xorq %[r2], %[r1]\n"
        "xorq %[r3], %[r2]\n"
        "xorq %[r4], %[r3]\n"
        "xorq %[r5], %[r4]\n"
        "xorq %[r6], %[r5]\n"
        "xorq %[r7], %[r6]\n"
        "xorq %[r0], %[r7]\n"
        "decq %[cnt]\n"
        "jnz 1b\n"
        : [r0] "+r"(r0), [r1] "+r"(r1), [r2] "+r"(r2), [r3] "+r"(r3),
          [r4] "+r"(r4), [r5] "+r"(r5), [r6] "+r"(r6), [r7] "+r"(r7),
          [cnt] "+r"(cnt)
        :
        : "cc");
    return r0 ^ r1 ^ r2 ^ r3 ^ r4 ^ r5 ^ r6 ^ r7;
#else
    volatile uint64_t acc = 0;
    for (uint64_t i = 0; i < iterations; ++i) {
        acc += i * 3;
    }
    return acc;
#endif
}

__attribute__((noinline))
float avx2_fma_fp32_kernel(uint64_t iterations) {
    __m256 a0 = _mm256_set1_ps(1.000001f);
    __m256 a1 = _mm256_set1_ps(1.000002f);
    __m256 a2 = _mm256_set1_ps(1.000003f);
    __m256 a3 = _mm256_set1_ps(1.000004f);
    __m256 a4 = _mm256_set1_ps(1.000005f);
    __m256 a5 = _mm256_set1_ps(1.000006f);
    __m256 a6 = _mm256_set1_ps(1.000007f);
    __m256 a7 = _mm256_set1_ps(1.000008f);
    __m256 a8 = _mm256_set1_ps(1.000009f);
    __m256 a9 = _mm256_set1_ps(1.000010f);

    const __m256 mul = _mm256_set1_ps(0.999999f);
    const __m256 add = _mm256_set1_ps(0.000001f);

    for (uint64_t i = 0; i < iterations; ++i) {
        a0 = _mm256_fmadd_ps(a0, mul, add);
        a1 = _mm256_fmadd_ps(a1, mul, add);
        a2 = _mm256_fmadd_ps(a2, mul, add);
        a3 = _mm256_fmadd_ps(a3, mul, add);
        a4 = _mm256_fmadd_ps(a4, mul, add);
        a5 = _mm256_fmadd_ps(a5, mul, add);
        a6 = _mm256_fmadd_ps(a6, mul, add);
        a7 = _mm256_fmadd_ps(a7, mul, add);
        a8 = _mm256_fmadd_ps(a8, mul, add);
        a9 = _mm256_fmadd_ps(a9, mul, add);
    }

    __m256 sum = _mm256_add_ps(
        _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)),
        _mm256_add_ps(_mm256_add_ps(a4, a5), _mm256_add_ps(_mm256_add_ps(a6, a7), _mm256_add_ps(a8, a9))));
    alignas(32) float out[8];
    _mm256_store_ps(out, sum);
    return out[0] + out[1] + out[2] + out[3] + out[4] + out[5] + out[6] + out[7];
}

__attribute__((noinline))
double avx2_fma_fp64_kernel(uint64_t iterations) {
    __m256d a0 = _mm256_set1_pd(1.000001);
    __m256d a1 = _mm256_set1_pd(1.000002);
    __m256d a2 = _mm256_set1_pd(1.000003);
    __m256d a3 = _mm256_set1_pd(1.000004);
    __m256d a4 = _mm256_set1_pd(1.000005);
    __m256d a5 = _mm256_set1_pd(1.000006);
    __m256d a6 = _mm256_set1_pd(1.000007);
    __m256d a7 = _mm256_set1_pd(1.000008);
    __m256d a8 = _mm256_set1_pd(1.000009);
    __m256d a9 = _mm256_set1_pd(1.000010);

    const __m256d mul = _mm256_set1_pd(0.999999);
    const __m256d add = _mm256_set1_pd(0.000001);

    for (uint64_t i = 0; i < iterations; ++i) {
        a0 = _mm256_fmadd_pd(a0, mul, add);
        a1 = _mm256_fmadd_pd(a1, mul, add);
        a2 = _mm256_fmadd_pd(a2, mul, add);
        a3 = _mm256_fmadd_pd(a3, mul, add);
        a4 = _mm256_fmadd_pd(a4, mul, add);
        a5 = _mm256_fmadd_pd(a5, mul, add);
        a6 = _mm256_fmadd_pd(a6, mul, add);
        a7 = _mm256_fmadd_pd(a7, mul, add);
        a8 = _mm256_fmadd_pd(a8, mul, add);
        a9 = _mm256_fmadd_pd(a9, mul, add);
    }

    __m256d sum = _mm256_add_pd(
        _mm256_add_pd(_mm256_add_pd(a0, a1), _mm256_add_pd(a2, a3)),
        _mm256_add_pd(_mm256_add_pd(a4, a5), _mm256_add_pd(_mm256_add_pd(a6, a7), _mm256_add_pd(a8, a9))));
    alignas(32) double out[4];
    _mm256_store_pd(out, sum);
    return out[0] + out[1] + out[2] + out[3];
}

uint64_t count_primes_range(uint64_t start, uint64_t end) {
    uint64_t count = 0;
    if (start <= 2 && end >= 2) ++count;
    uint64_t n = (start < 3) ? 3 : (start | 1ULL);
    for (; n <= end; n += 2) {
        bool prime = true;
        for (uint64_t d = 3; d * d <= n; d += 2) {
            if (n % d == 0) {
                prime = false;
                break;
            }
        }
        if (prime) ++count;
    }
    return count;
}

template <typename Fn>
double run_mt(int threads, Fn&& fn) {
    std::vector<std::thread> workers;
    workers.reserve(threads);
    volatile double sink = 0.0;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};

    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&]() {
            ready.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {
            }
            volatile double r = static_cast<double>(fn());
            sink = r;
        });
    }

    while (ready.load(std::memory_order_acquire) < threads) {
    }
    auto t0 = Clock::now();
    go.store(true, std::memory_order_release);
    for (auto& w : workers) w.join();
    auto t1 = Clock::now();
    (void)sink;
    return elapsed_sec(t0, t1);
}

void pin_to_cpu(int cpu_id) {
#ifdef __linux__
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_id, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#else
    (void)cpu_id;
#endif
}

double measure_cache_latency_ns(size_t bytes, uint64_t hops) {
    const size_t stride = 64;
    const size_t num_nodes = bytes / stride;
    void* mem = std::aligned_alloc(64, bytes);
    if (!mem) return 0.0;

    std::vector<uint32_t> order(num_nodes);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 rng(0xCAFEBABEULL + bytes);
    for (size_t i = num_nodes - 1; i > 0; --i) {
        std::uniform_int_distribution<size_t> dist(0, i - 1);
        std::swap(order[i], order[dist(rng)]);
    }

    char* base = static_cast<char*>(mem);
    for (size_t i = 0; i < num_nodes; ++i) {
        uint32_t cur = order[i];
        uint32_t nxt = order[(i + 1) % num_nodes];
        *reinterpret_cast<void**>(base + static_cast<size_t>(cur) * stride) =
            base + static_cast<size_t>(nxt) * stride;
    }

    void* p = base;
    for (uint64_t h = 0; h < std::min<uint64_t>(hops / 10, 100000ULL); ++h) {
        p = *reinterpret_cast<void**>(p);
    }

    auto t0 = Clock::now();
    for (uint64_t h = 0; h < hops; ++h) {
        p = *reinterpret_cast<void**>(p);
    }
    auto t1 = Clock::now();
    volatile uintptr_t sink = reinterpret_cast<uintptr_t>(p);
    (void)sink;
    std::free(mem);
    return (elapsed_sec(t0, t1) * 1e9) / static_cast<double>(hops);
}

#ifdef __SSE4_2__
__attribute__((noinline))
uint64_t crc32c_kernel(const uint64_t* data, size_t count, int passes) {
    uint64_t crc0 = 0x123456789ABCDEF0ULL;
    uint64_t crc1 = 0x0FEDCBA987654321ULL;
    for (int p = 0; p < passes; ++p) {
        for (size_t i = 0; i + 1 < count; i += 2) {
            crc0 = _mm_crc32_u64(crc0, data[i]);
            crc1 = _mm_crc32_u64(crc1, data[i + 1]);
        }
    }
    return crc0 ^ crc1;
}
#endif

#ifdef __AES__
__attribute__((noinline))
uint64_t aes128_kernel(size_t blocks, uint64_t iters) {
    __m128i key = _mm_set_epi32(0x12345678, 0x9ABCDEF0, 0x0F1E2D3C, 0x4B5A6978);
    __m128i s0 = _mm_set1_epi64x(1);
    __m128i s1 = _mm_set1_epi64x(2);
    __m128i s2 = _mm_set1_epi64x(3);
    __m128i s3 = _mm_set1_epi64x(4);
    for (uint64_t it = 0; it < iters; ++it) {
        for (size_t b = 0; b < blocks; ++b) {
            s0 = _mm_aesenc_si128(s0, key);
            s1 = _mm_aesenc_si128(s1, key);
            s2 = _mm_aesenc_si128(s2, key);
            s3 = _mm_aesenc_si128(s3, key);
        }
    }
    __m128i res = _mm_xor_si128(_mm_xor_si128(s0, s1), _mm_xor_si128(s2, s3));
    return static_cast<uint64_t>(_mm_cvtsi128_si64(res));
}
#endif

} // namespace

std::vector<Metric> run_cpu_benchmark(const BenchOptions& opts) {
    std::vector<Metric> out;
    int threads = opts.threads > 0 ? opts.threads
                                   : static_cast<int>(std::thread::hardware_concurrency());
    if (threads <= 0) threads = 1;

    const uint64_t int_iters = opts.quick ? 50'000'000ULL : 200'000'000ULL;
    const uint64_t fma_iters = opts.quick ? 40'000'000ULL : 150'000'000ULL;

    // Warmup
    volatile auto w = asm_int_ilp_kernel(1'000'000ULL);
    (void)w;

    // 1. Single-thread ASM Integer ILP (24 ops/iter)
    {
        auto t0 = Clock::now();
        volatile uint64_t sink = asm_int_ilp_kernel(int_iters);
        auto t1 = Clock::now();
        (void)sink;
        double sec = elapsed_sec(t0, t1);
        double giops = (static_cast<double>(int_iters) * 24.0) / (sec * 1e9);
        out.push_back({"CPU", "Int ALU (1T, x86-64 asm)", giops, "GIOPS", ""});
    }

    // 2. Multi-thread ASM Integer ILP
    {
        double sec = run_mt(threads, [&]() { return asm_int_ilp_kernel(int_iters); });
        double giops = (static_cast<double>(int_iters) * 24.0 * threads) / (sec * 1e9);
        out.push_back({"CPU", "Int ALU (" + std::to_string(threads) + "T, x86-64 asm)", giops, "GIOPS", ""});
    }

    // 3. Single-thread AVX2 FMA FP32 (10 FMAs * 8 lanes * 2 ops = 160 FLOPs/iter)
    {
        auto t0 = Clock::now();
        volatile float sink = avx2_fma_fp32_kernel(fma_iters);
        auto t1 = Clock::now();
        (void)sink;
        double sec = elapsed_sec(t0, t1);
        double gflops = (static_cast<double>(fma_iters) * 160.0) / (sec * 1e9);
        out.push_back({"CPU", "FP32 FMA (1T, AVX2)", gflops, "GFLOPS", ""});
    }

    // 4. Multi-thread AVX2 FMA FP32
    {
        double sec = run_mt(threads, [&]() { return avx2_fma_fp32_kernel(fma_iters); });
        double gflops = (static_cast<double>(fma_iters) * 160.0 * threads) / (sec * 1e9);
        out.push_back({"CPU", "FP32 FMA (" + std::to_string(threads) + "T, AVX2)", gflops, "GFLOPS", ""});
    }

    // 5. Multi-thread AVX2 FMA FP64 (10 FMAs * 4 lanes * 2 ops = 80 FLOPs/iter)
    {
        double sec = run_mt(threads, [&]() { return avx2_fma_fp64_kernel(fma_iters); });
        double gflops = (static_cast<double>(fma_iters) * 80.0 * threads) / (sec * 1e9);
        out.push_back({"CPU", "FP64 FMA (" + std::to_string(threads) + "T, AVX2)", gflops, "GFLOPS", ""});
    }

    // 6. Multi-threaded Prime Sieve (mixed branch/integer workload)
    {
        const uint64_t limit = opts.quick ? 2'000'000ULL : 6'000'000ULL;
        std::atomic<uint64_t> next_chunk{2};
        const uint64_t chunk_size = 50'000ULL;
        std::atomic<uint64_t> total_primes{0};

        auto t0 = Clock::now();
        std::vector<std::thread> workers;
        for (int t = 0; t < threads; ++t) {
            workers.emplace_back([&]() {
                uint64_t local = 0;
                while (true) {
                    uint64_t s = next_chunk.fetch_add(chunk_size, std::memory_order_relaxed);
                    if (s > limit) break;
                    uint64_t e = std::min(limit, s + chunk_size - 1);
                    local += count_primes_range(s, e);
                }
                total_primes.fetch_add(local, std::memory_order_relaxed);
            });
        }
        for (auto& w : workers) w.join();
        auto t1 = Clock::now();
        double ms = elapsed_sec(t0, t1) * 1000.0;
        out.push_back({"CPU", "Prime Trial (" + std::to_string(threads) + "T, to " + std::to_string(limit / 1000000) + "M)",
                       ms, "ms", std::to_string(total_primes.load()) + " primes"});
    }

    // 7. Cache Hierarchy Latency Sweep (L1 / L2 / L3 / DRAM)
    {
        struct Level { const char* name; size_t bytes; uint64_t hops; };
        const Level levels[] = {
            {"L1d Cache Latency (16K)", 16ULL * 1024, opts.quick ? 10'000'000ULL : 40'000'000ULL},
            {"L2 Cache Latency (256K)", 256ULL * 1024, opts.quick ? 5'000'000ULL : 20'000'000ULL},
            {"L3 Cache Latency (8M)", 8ULL * 1024 * 1024, opts.quick ? 2'000'000ULL : 8'000'000ULL},
        };
        for (const auto& lv : levels) {
            double ns = measure_cache_latency_ns(lv.bytes, lv.hops);
            out.push_back({"CPU", lv.name, ns, "ns", "64B pointer-chase"});
        }
    }

    // 8. Core-to-Core Atomic Ping-Pong Latency
    if (threads >= 2) {
        alignas(64) std::atomic<uint64_t> ping{0};
        const uint64_t rounds = opts.quick ? 200'000ULL : 1'000'000ULL;
        int core_a = 0;
        int core_b = (threads >= 4) ? (threads / 2) : 1;
        std::atomic<bool> ready_b{false};

        std::thread tb([&]() {
            pin_to_cpu(core_b);
            ready_b.store(true, std::memory_order_release);
            for (uint64_t r = 0; r < rounds; ++r) {
                while (ping.load(std::memory_order_acquire) != (r * 2 + 1)) {}
                ping.store(r * 2 + 2, std::memory_order_release);
            }
        });

        pin_to_cpu(core_a);
        while (!ready_b.load(std::memory_order_acquire)) {}
        auto t0 = Clock::now();
        for (uint64_t r = 0; r < rounds; ++r) {
            ping.store(r * 2 + 1, std::memory_order_release);
            while (ping.load(std::memory_order_acquire) != (r * 2 + 2)) {}
        }
        auto t1 = Clock::now();
        tb.join();
        // Each round has 2 transfers (A->B and B->A)
        double ns_one_way = (elapsed_sec(t0, t1) * 1e9) / static_cast<double>(rounds * 2);
        out.push_back({"CPU", "Core-to-Core Latency", ns_one_way, "ns",
                       "CPU " + std::to_string(core_a) + " <-> CPU " + std::to_string(core_b)});
    }

#ifdef __SSE4_2__
    // 9. Hardware CRC32C Throughput (1T)
    {
        const size_t bytes = 16ULL * 1024 * 1024;
        const int passes = opts.quick ? 16 : 64;
        std::vector<uint64_t> data(bytes / sizeof(uint64_t), 0xA5A55A5A12345678ULL);
        auto t0 = Clock::now();
        volatile uint64_t sink = crc32c_kernel(data.data(), data.size(), passes);
        auto t1 = Clock::now();
        (void)sink;
        double gb_s = (static_cast<double>(bytes) * passes) / (elapsed_sec(t0, t1) * 1e9);
        out.push_back({"CPU", "CRC32C (1T, SSE4.2)", gb_s, "GB/s", ""});
    }
#endif

#ifdef __AES__
    // 10. Hardware AES-128 Round Throughput (1T & MT)
    {
        const size_t blocks_per_iter = 10; // 4 lanes * 10 rounds * 16B = 640B/iter
        const uint64_t iters = opts.quick ? 2'000'000ULL : 8'000'000ULL;
        const double bytes_per_thread = static_cast<double>(iters) * blocks_per_iter * 4.0 * 16.0;

        auto t0 = Clock::now();
        volatile uint64_t sink = aes128_kernel(blocks_per_iter, iters);
        auto t1 = Clock::now();
        (void)sink;
        double gb_s_1t = bytes_per_thread / (elapsed_sec(t0, t1) * 1e9);
        out.push_back({"CPU", "AES-128 (1T, AES-NI)", gb_s_1t, "GB/s", ""});

        double sec_mt = run_mt(threads, [&]() { return aes128_kernel(blocks_per_iter, iters); });
        double gb_s_mt = (bytes_per_thread * threads) / (sec_mt * 1e9);
        out.push_back({"CPU", "AES-128 (" + std::to_string(threads) + "T, AES-NI)", gb_s_mt, "GB/s", ""});
    }
#endif

    return out;
}

} // namespace sysbench
