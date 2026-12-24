#include "sysbench/common.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <numeric>
#include <random>
#include <sys/mman.h>
#include <thread>
#include <vector>

namespace sysbench {
namespace {

struct AlignedBuf {
    void* ptr = nullptr;
    size_t size = 0;

    explicit AlignedBuf(size_t bytes, bool hugepage = true) : size(bytes) {
        ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr == MAP_FAILED) {
            ptr = nullptr;
            return;
        }
#ifdef MADV_HUGEPAGE
        madvise(ptr, bytes, hugepage ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
#else
        (void)hugepage;
#endif
        // Fault in all pages
        std::memset(ptr, 1, bytes);
    }

    ~AlignedBuf() {
        if (ptr) munmap(ptr, size);
    }

    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
};

__attribute__((noinline))
uint64_t avx2_read_range(const char* src, size_t bytes) {
    const __m256i* p = reinterpret_cast<const __m256i*>(src);
    size_t n = bytes / 32;
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256();
    __m256i acc3 = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc0 = _mm256_xor_si256(acc0, _mm256_load_si256(p + i));
        acc1 = _mm256_xor_si256(acc1, _mm256_load_si256(p + i + 1));
        acc2 = _mm256_xor_si256(acc2, _mm256_load_si256(p + i + 2));
        acc3 = _mm256_xor_si256(acc3, _mm256_load_si256(p + i + 3));
    }
    __m256i total = _mm256_xor_si256(_mm256_xor_si256(acc0, acc1),
                                     _mm256_xor_si256(acc2, acc3));
    alignas(32) uint64_t out[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(out), total);
    return out[0] ^ out[1] ^ out[2] ^ out[3];
}

__attribute__((noinline))
void avx2_write_nt_range(char* dst, size_t bytes, uint64_t val) {
    __m256i* p = reinterpret_cast<__m256i*>(dst);
    size_t n = bytes / 32;
    __m256i v = _mm256_set1_epi64x(static_cast<long long>(val));
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        _mm256_stream_si256(p + i, v);
        _mm256_stream_si256(p + i + 1, v);
        _mm256_stream_si256(p + i + 2, v);
        _mm256_stream_si256(p + i + 3, v);
    }
    _mm_sfence();
}

__attribute__((noinline))
void avx2_copy_nt_range(char* dst, const char* src, size_t bytes) {
    __m256i* d = reinterpret_cast<__m256i*>(dst);
    const __m256i* s = reinterpret_cast<const __m256i*>(src);
    size_t n = bytes / 32;
    for (size_t i = 0; i + 4 <= n; i += 4) {
        __m256i v0 = _mm256_load_si256(s + i);
        __m256i v1 = _mm256_load_si256(s + i + 1);
        __m256i v2 = _mm256_load_si256(s + i + 2);
        __m256i v3 = _mm256_load_si256(s + i + 3);
        _mm256_stream_si256(d + i, v0);
        _mm256_stream_si256(d + i + 1, v1);
        _mm256_stream_si256(d + i + 2, v2);
        _mm256_stream_si256(d + i + 3, v3);
    }
    _mm_sfence();
}

__attribute__((noinline))
void avx2_triad_range(double* a, const double* b, const double* c, size_t count, double scalar) {
    __m256d s = _mm256_set1_pd(scalar);
    for (size_t i = 0; i + 4 <= count; i += 4) {
        __m256d vb = _mm256_load_pd(b + i);
        __m256d vc = _mm256_load_pd(c + i);
        __m256d res = _mm256_fmadd_pd(s, vc, vb);
        _mm256_stream_pd(a + i, res);
    }
    _mm_sfence();
}

template <typename Fn>
double run_partitioned(int threads, size_t total_bytes, int passes, Fn&& fn) {
    size_t chunk = (total_bytes / threads) & ~static_cast<size_t>(4095);
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> workers;
    workers.reserve(threads);

    for (int t = 0; t < threads; ++t) {
        size_t offset = static_cast<size_t>(t) * chunk;
        size_t len = (t == threads - 1) ? (total_bytes - offset) : chunk;
        len &= ~static_cast<size_t>(127);
        workers.emplace_back([&, offset, len]() {
            ready.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {
            }
            for (int p = 0; p < passes; ++p) {
                fn(offset, len);
            }
        });
    }

    while (ready.load(std::memory_order_acquire) < threads) {
    }
    auto t0 = Clock::now();
    go.store(true, std::memory_order_release);
    for (auto& w : workers) w.join();
    auto t1 = Clock::now();
    return elapsed_sec(t0, t1);
}

} // namespace

std::vector<Metric> run_ram_benchmark(const BenchOptions& opts) {
    std::vector<Metric> out;
    int threads = opts.threads > 0 ? opts.threads
                                   : static_cast<int>(std::thread::hardware_concurrency());
    if (threads <= 0) threads = 1;

    const size_t buf_bytes = opts.quick ? (256ULL * 1024 * 1024) : (512ULL * 1024 * 1024);
    const int passes = opts.quick ? 3 : 6;

    AlignedBuf buf_a(buf_bytes);
    AlignedBuf buf_b(buf_bytes);
    AlignedBuf buf_c(buf_bytes);
    if (!buf_a.ptr || !buf_b.ptr || !buf_c.ptr) {
        out.push_back({"RAM", "Allocation", 0.0, "GB/s", "mmap failed"});
        return out;
    }

    char* A = static_cast<char*>(buf_a.ptr);
    char* B = static_cast<char*>(buf_b.ptr);
    char* C = static_cast<char*>(buf_c.ptr);

    volatile uint64_t sink = 0;

    // 1. Single-thread Sequential Read
    {
        auto t0 = Clock::now();
        for (int p = 0; p < passes; ++p) sink ^= avx2_read_range(A, buf_bytes);
        auto t1 = Clock::now();
        double gb_s = (static_cast<double>(buf_bytes) * passes) / (elapsed_sec(t0, t1) * 1e9);
        out.push_back({"RAM", "Seq Read (1T, AVX2)", gb_s, "GB/s", ""});
    }

    // 2. Multi-thread Sequential Read
    {
        std::atomic<uint64_t> mt_sink{0};
        double sec = run_partitioned(threads, buf_bytes, passes, [&](size_t off, size_t len) {
            mt_sink.fetch_xor(avx2_read_range(A + off, len), std::memory_order_relaxed);
        });
        sink ^= mt_sink.load();
        double gb_s = (static_cast<double>(buf_bytes) * passes) / (sec * 1e9);
        out.push_back({"RAM", "Seq Read (" + std::to_string(threads) + "T, AVX2)", gb_s, "GB/s", ""});
    }

    // 3. Multi-thread Sequential Write (non-temporal)
    {
        double sec = run_partitioned(threads, buf_bytes, passes, [&](size_t off, size_t len) {
            avx2_write_nt_range(A + off, len, 0x123456789ABCDEF0ULL);
        });
        double gb_s = (static_cast<double>(buf_bytes) * passes) / (sec * 1e9);
        out.push_back({"RAM", "Seq Write (" + std::to_string(threads) + "T, NT)", gb_s, "GB/s", ""});
    }

    // 4. Multi-thread Copy (Read + Write = 2x buf_bytes traffic)
    {
        double sec = run_partitioned(threads, buf_bytes, passes, [&](size_t off, size_t len) {
            avx2_copy_nt_range(A + off, B + off, len);
        });
        double gb_s = (2.0 * static_cast<double>(buf_bytes) * passes) / (sec * 1e9);
        out.push_back({"RAM", "Copy (" + std::to_string(threads) + "T, AVX2)", gb_s, "GB/s", ""});
    }

    // 5. Multi-thread STREAM Triad (2 Reads + 1 Write = 3x buf_bytes traffic)
    {
        double* dA = reinterpret_cast<double*>(A);
        double* dB = reinterpret_cast<double*>(B);
        double* dC = reinterpret_cast<double*>(C);
        double sec = run_partitioned(threads, buf_bytes, passes, [&](size_t off, size_t len) {
            size_t elem_off = off / sizeof(double);
            size_t elem_len = len / sizeof(double);
            avx2_triad_range(dA + elem_off, dB + elem_off, dC + elem_off, elem_len, 3.14159);
        });
        double gb_s = (3.0 * static_cast<double>(buf_bytes) * passes) / (sec * 1e9);
        out.push_back({"RAM", "STREAM Triad (" + std::to_string(threads) + "T)", gb_s, "GB/s", ""});
    }

    // 6. Random Pointer-Chasing Latency (256 MiB, 64B stride nodes): THP (2M) vs 4K pages
    {
        const size_t lat_bytes = 256ULL * 1024 * 1024;
        const size_t stride = 64; // 1 cache line
        const size_t num_nodes = lat_bytes / stride;

        // Build a single random cyclic permutation (Sattolo's algorithm)
        std::vector<uint32_t> order(num_nodes);
        std::iota(order.begin(), order.end(), 0);
        std::mt19937_64 rng(42);
        for (size_t i = num_nodes - 1; i > 0; --i) {
            std::uniform_int_distribution<size_t> dist(0, i - 1);
            std::swap(order[i], order[dist(rng)]);
        }

        const uint64_t hops = opts.quick ? 5'000'000ULL : 20'000'000ULL;
        auto measure_chase = [&](char* base) -> double {
            for (size_t i = 0; i < num_nodes; ++i) {
                uint32_t cur = order[i];
                uint32_t nxt = order[(i + 1) % num_nodes];
                void* next_ptr = base + static_cast<size_t>(nxt) * stride;
                *reinterpret_cast<void**>(base + static_cast<size_t>(cur) * stride) = next_ptr;
            }
            void* p = base;
            auto t0 = Clock::now();
            for (uint64_t h = 0; h < hops; ++h) {
                p = *reinterpret_cast<void**>(p);
            }
            auto t1 = Clock::now();
            sink ^= reinterpret_cast<uintptr_t>(p);
            return (elapsed_sec(t0, t1) * 1e9) / static_cast<double>(hops);
        };

        double ns_thp = measure_chase(A);
        out.push_back({"RAM", "Random Latency (256M, THP)", ns_thp, "ns", "2M hugepages"});

        AlignedBuf buf_4k(lat_bytes, false);
        if (buf_4k.ptr) {
            double ns_4k = measure_chase(static_cast<char*>(buf_4k.ptr));
            out.push_back({"RAM", "Random Latency (256M, 4K)", ns_4k, "ns", "NOHUGEPAGE (TLB)"});
        }
    }

    (void)sink;
    return out;
}

} // namespace sysbench
