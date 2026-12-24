#include "sysbench/common.hpp"

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

namespace sysbench {
namespace {

static char g_active_tmp_path[512] = {0};

void ssd_signal_handler(int sig) {
    if (g_active_tmp_path[0] != '\0') {
        unlink(g_active_tmp_path);
        g_active_tmp_path[0] = '\0';
    }
    std::signal(sig, SIG_DFL);
    std::raise(sig);
}

struct TempFileGuard {
    std::string path;
    int fd = -1;
    void arm(const std::string& p) {
        path = p;
        std::snprintf(g_active_tmp_path, sizeof(g_active_tmp_path), "%s", p.c_str());
        std::signal(SIGINT, ssd_signal_handler);
        std::signal(SIGTERM, ssd_signal_handler);
    }
    ~TempFileGuard() {
        if (fd >= 0) close(fd);
        if (!path.empty()) std::remove(path.c_str());
        g_active_tmp_path[0] = '\0';
    }
};

struct AlignedMem {
    void* ptr = nullptr;
    explicit AlignedMem(size_t align, size_t size) {
        ptr = std::aligned_alloc(align, size);
    }
    ~AlignedMem() { std::free(ptr); }
    AlignedMem(const AlignedMem&) = delete;
    AlignedMem& operator=(const AlignedMem&) = delete;
};

bool write_all(int fd, const void* buf, size_t len) {
    const char* p = static_cast<const char*>(buf);
    size_t left = len;
    while (left > 0) {
        ssize_t n = write(fd, p, left);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        p += n;
        left -= static_cast<size_t>(n);
    }
    return true;
}

bool read_all(int fd, void* buf, size_t len) {
    char* p = static_cast<char*>(buf);
    size_t left = len;
    while (left > 0) {
        ssize_t n = read(fd, p, left);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        p += n;
        left -= static_cast<size_t>(n);
    }
    return true;
}

// Minimal raw Linux io_uring wrapper for async QD=32 random 4K I/O
struct IoUringCtx {
    int ring_fd = -1;
    void* sq_ptr = MAP_FAILED;
    void* cq_ptr = MAP_FAILED;
    size_t sq_sz = 0;
    size_t cq_sz = 0;
    io_uring_sqe* sqes = nullptr;
    size_t sqes_sz = 0;

    uint32_t* sq_head = nullptr;
    uint32_t* sq_tail = nullptr;
    uint32_t* sq_mask = nullptr;
    uint32_t* sq_array = nullptr;

    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    uint32_t* cq_mask = nullptr;
    io_uring_cqe* cqes = nullptr;

    bool init(uint32_t entries, std::string& err_msg) {
        io_uring_params p{};
        ring_fd = static_cast<int>(syscall(__NR_io_uring_setup, entries, &p));
        if (ring_fd < 0) {
            err_msg = std::string("io_uring_setup: ") + std::strerror(errno);
            return false;
        }

        sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_sz > sq_sz) sq_sz = cq_sz;
            cq_sz = sq_sz;
        }
        sq_ptr = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED,
                      ring_fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) {
            err_msg = std::string("mmap sq: ") + std::strerror(errno);
            return false;
        }

        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED,
                          ring_fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) {
                err_msg = std::string("mmap cq: ") + std::strerror(errno);
                return false;
            }
        }

        sqes_sz = p.sq_entries * sizeof(io_uring_sqe);
        sqes = static_cast<io_uring_sqe*>(
            mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED,
                 ring_fd, IORING_OFF_SQES));
        if (sqes == MAP_FAILED) {
            sqes = nullptr;
            err_msg = std::string("mmap sqes: ") + std::strerror(errno);
            return false;
        }

        char* sq_base = static_cast<char*>(sq_ptr);
        char* cq_base = static_cast<char*>(cq_ptr);
        sq_head = reinterpret_cast<uint32_t*>(sq_base + p.sq_off.head);
        sq_tail = reinterpret_cast<uint32_t*>(sq_base + p.sq_off.tail);
        sq_mask = reinterpret_cast<uint32_t*>(sq_base + p.sq_off.ring_mask);
        sq_array = reinterpret_cast<uint32_t*>(sq_base + p.sq_off.array);

        cq_head = reinterpret_cast<uint32_t*>(cq_base + p.cq_off.head);
        cq_tail = reinterpret_cast<uint32_t*>(cq_base + p.cq_off.tail);
        cq_mask = reinterpret_cast<uint32_t*>(cq_base + p.cq_off.ring_mask);
        cqes = reinterpret_cast<io_uring_cqe*>(cq_base + p.cq_off.cqes);
        return true;
    }

    ~IoUringCtx() {
        if (sqes) munmap(sqes, sqes_sz);
        if (cq_ptr != MAP_FAILED && cq_ptr != sq_ptr) munmap(cq_ptr, cq_sz);
        if (sq_ptr != MAP_FAILED) munmap(sq_ptr, sq_sz);
        if (ring_fd >= 0) close(ring_fd);
    }

    bool run_rand_4k(int fd, uint8_t opcode, char* buf_pool, size_t qd,
                     int total_ops, size_t max_4k_blocks, std::mt19937_64& rng) {
        std::uniform_int_distribution<size_t> dist(0, max_4k_blocks - 1);
        int submitted = 0;
        int completed = 0;
        int inflight = 0;

        while (completed < total_ops) {
            uint32_t to_submit = 0;
            uint32_t tail = *sq_tail;
            while (inflight < static_cast<int>(qd) && submitted < total_ops) {
                uint32_t idx = tail & *sq_mask;
                io_uring_sqe& sqe = sqes[idx];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode = opcode;
                sqe.fd = fd;
                sqe.off = static_cast<uint64_t>(dist(rng)) * 4096ULL;
                sqe.addr = reinterpret_cast<uint64_t>(buf_pool + (submitted % qd) * 4096ULL);
                sqe.len = 4096;
                sq_array[idx] = idx;
                ++tail;
                ++submitted;
                ++inflight;
                ++to_submit;
            }
            if (to_submit > 0) {
                std::atomic_thread_fence(std::memory_order_release);
                *sq_tail = tail;
            }
            long ret = syscall(__NR_io_uring_enter, ring_fd, to_submit, 1, IORING_ENTER_GETEVENTS, nullptr, 0);
            if (ret < 0 && errno != EINTR) return false;

            std::atomic_thread_fence(std::memory_order_acquire);
            uint32_t head = *cq_head;
            while (head != *cq_tail) {
                const io_uring_cqe& cqe = cqes[head & *cq_mask];
                if (cqe.res < 0) return false;
                ++head;
                ++completed;
                --inflight;
            }
            std::atomic_thread_fence(std::memory_order_release);
            *cq_head = head;
        }
        return true;
    }
};

} // namespace

std::vector<Metric> run_ssd_benchmark(const BenchOptions& opts) {
    std::vector<Metric> out;

    std::string dir = opts.ssd_path.empty() ? "." : opts.ssd_path;
    if (dir.back() == '/') dir.pop_back();
    TempFileGuard guard;
    guard.arm(dir + "/.sysbench_ssd_" + std::to_string(getpid()) + ".bin");

    bool direct = true;
    int fd = open(guard.path.c_str(), O_CREAT | O_RDWR | O_TRUNC | O_DIRECT, 0600);
    if (fd < 0) {
        direct = false;
        fd = open(guard.path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
    }
    if (fd < 0) {
        out.push_back({"SSD", "Open Temp File", 0.0, "MB/s", std::strerror(errno)});
        return out;
    }
    guard.fd = fd;

    const size_t block_size = 1024ULL * 1024; // 1 MiB
    const size_t total_bytes = opts.quick ? (256ULL * 1024 * 1024) : (1024ULL * 1024 * 1024);
    const size_t num_blocks = total_bytes / block_size;
    std::string mode_note = direct ? "O_DIRECT" : "buffered+fsync";

    AlignedMem buf(4096, block_size);
    if (!buf.ptr) {
        out.push_back({"SSD", "Buffer Alloc", 0.0, "MB/s", "aligned_alloc failed"});
        return out;
    }
    // Fill with non-zero pattern to defeat sparse/zero-dedup
    uint64_t* u64 = static_cast<uint64_t*>(buf.ptr);
    for (size_t i = 0; i < block_size / sizeof(uint64_t); ++i) {
        u64[i] = 0x9E3779B97F4A7C15ULL ^ (i * 0xBF58476D1CE4E5B9ULL);
    }

    // 1. Sequential Write
    {
        lseek(fd, 0, SEEK_SET);
        auto t0 = Clock::now();
        bool ok = true;
        for (size_t i = 0; i < num_blocks; ++i) {
            if (!write_all(fd, buf.ptr, block_size)) {
                ok = false;
                break;
            }
        }
        if (ok) fsync(fd);
        auto t1 = Clock::now();
        if (ok) {
            double mb_s = (static_cast<double>(total_bytes) / (1024.0 * 1024.0)) / elapsed_sec(t0, t1);
            out.push_back({"SSD", "Seq Write (1M)", mb_s, "MB/s", mode_note});
        } else {
            out.push_back({"SSD", "Seq Write (1M)", 0.0, "MB/s", std::strerror(errno)});
        }
    }

    // Drop page cache if buffered
    if (!direct) {
        posix_fadvise(fd, 0, static_cast<off_t>(total_bytes), POSIX_FADV_DONTNEED);
    }

    // 2. Sequential Read
    {
        lseek(fd, 0, SEEK_SET);
        auto t0 = Clock::now();
        bool ok = true;
        for (size_t i = 0; i < num_blocks; ++i) {
            if (!read_all(fd, buf.ptr, block_size)) {
                ok = false;
                break;
            }
        }
        auto t1 = Clock::now();
        if (ok) {
            double mb_s = (static_cast<double>(total_bytes) / (1024.0 * 1024.0)) / elapsed_sec(t0, t1);
            out.push_back({"SSD", "Seq Read (1M)", mb_s, "MB/s", mode_note});
        } else {
            out.push_back({"SSD", "Seq Read (1M)", 0.0, "MB/s", std::strerror(errno)});
        }
    }

    // 3. Random 4K Read
    const size_t io_4k = 4096;
    const size_t max_4k_blocks = total_bytes / io_4k;
    std::mt19937_64 rng(1337);
    std::uniform_int_distribution<size_t> dist(0, max_4k_blocks - 1);

    {
        const int ops = opts.quick ? 8192 : 32768;
        auto t0 = Clock::now();
        bool ok = true;
        for (int i = 0; i < ops; ++i) {
            off_t off = static_cast<off_t>(dist(rng) * io_4k);
            if (pread(fd, buf.ptr, io_4k, off) != static_cast<ssize_t>(io_4k)) {
                ok = false;
                break;
            }
        }
        auto t1 = Clock::now();
        if (ok) {
            double sec = elapsed_sec(t0, t1);
            double iops = static_cast<double>(ops) / sec;
            double mb_s = (static_cast<double>(ops) * io_4k / (1024.0 * 1024.0)) / sec;
            out.push_back({"SSD", "Rand 4K Read", iops, "IOPS",
                           std::to_string(static_cast<int>(mb_s + 0.5)) + " MB/s (" + mode_note + ")"});
        } else {
            out.push_back({"SSD", "Rand 4K Read", 0.0, "IOPS", std::strerror(errno)});
        }
    }

    // 4. Random 4K Write
    {
        const int ops = opts.quick ? 4096 : 16384;
        auto t0 = Clock::now();
        bool ok = true;
        for (int i = 0; i < ops; ++i) {
            off_t off = static_cast<off_t>(dist(rng) * io_4k);
            if (pwrite(fd, buf.ptr, io_4k, off) != static_cast<ssize_t>(io_4k)) {
                ok = false;
                break;
            }
        }
        if (ok) fdatasync(fd);
        auto t1 = Clock::now();
        if (ok) {
            double sec = elapsed_sec(t0, t1);
            double iops = static_cast<double>(ops) / sec;
            double mb_s = (static_cast<double>(ops) * io_4k / (1024.0 * 1024.0)) / sec;
            out.push_back({"SSD", "Rand 4K Write", iops, "IOPS",
                           std::to_string(static_cast<int>(mb_s + 0.5)) + " MB/s (" + mode_note + ")"});
        } else {
            out.push_back({"SSD", "Rand 4K Write", 0.0, "IOPS", std::strerror(errno)});
        }
    }

    // 5. io_uring Async Random 4K (QD=32) Read & Write
    {
        const size_t qd = 32;
        AlignedMem pool(4096, qd * io_4k);
        IoUringCtx ring;
        std::string uring_err;
        if (pool.ptr && ring.init(64, uring_err)) {
            char* p = static_cast<char*>(pool.ptr);
            for (size_t i = 0; i < (qd * io_4k) / sizeof(uint64_t); ++i) {
                reinterpret_cast<uint64_t*>(p)[i] = 0x5A5A5A5A12345678ULL ^ i;
            }

            const int r_ops = opts.quick ? 32768 : 131072;
            auto t0 = Clock::now();
            bool r_ok = ring.run_rand_4k(fd, IORING_OP_READ, p, qd, r_ops, max_4k_blocks, rng);
            auto t1 = Clock::now();
            if (r_ok) {
                double sec = elapsed_sec(t0, t1);
                double iops = static_cast<double>(r_ops) / sec;
                double mb_s = (static_cast<double>(r_ops) * io_4k / (1024.0 * 1024.0)) / sec;
                out.push_back({"SSD", "Rand 4K Read (QD32)", iops, "IOPS",
                               std::to_string(static_cast<int>(mb_s + 0.5)) + " MB/s (io_uring, " + mode_note + ")"});
            }

            const int w_ops = opts.quick ? 16384 : 65536;
            auto t2 = Clock::now();
            bool w_ok = ring.run_rand_4k(fd, IORING_OP_WRITE, p, qd, w_ops, max_4k_blocks, rng);
            if (w_ok) fdatasync(fd);
            auto t3 = Clock::now();
            if (w_ok) {
                double sec = elapsed_sec(t2, t3);
                double iops = static_cast<double>(w_ops) / sec;
                double mb_s = (static_cast<double>(w_ops) * io_4k / (1024.0 * 1024.0)) / sec;
                out.push_back({"SSD", "Rand 4K Write (QD32)", iops, "IOPS",
                               std::to_string(static_cast<int>(mb_s + 0.5)) + " MB/s (io_uring, " + mode_note + ")"});
            }
        }
    }

    return out;
}

} // namespace sysbench
