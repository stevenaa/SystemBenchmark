#include "common.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace sysbench {
namespace {

struct TempFileGuard {
    std::string path;
    int fd = -1;
    ~TempFileGuard() {
        if (fd >= 0) close(fd);
        if (!path.empty()) std::remove(path.c_str());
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

} // namespace

std::vector<Metric> run_ssd_benchmark(const BenchOptions& opts) {
    std::vector<Metric> out;

    std::string dir = opts.ssd_path.empty() ? "." : opts.ssd_path;
    if (dir.back() == '/') dir.pop_back();
    TempFileGuard guard;
    guard.path = dir + "/.sysbench_ssd_" + std::to_string(getpid()) + ".bin";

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

    return out;
}

} // namespace sysbench
