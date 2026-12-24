#include <cstdint>
#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>
#include <omp.h>

static constexpr double X_MIN = -2.0;
static constexpr double Y_MAX = 1.25;
static constexpr double SPAN = 2.5;
static constexpr int MAX_ITER = 1000;

// Simple version: plain loops, no OpenMP, no symmetry.
static std::vector<std::uint16_t> compute_simple(int n) {
    std::vector<std::uint16_t> out(static_cast<std::size_t>(n) * static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        double y = Y_MAX - SPAN * static_cast<double>(i) / static_cast<double>(n - 1);
        for (int j = 0; j < n; ++j) {
            double x = X_MIN + SPAN * static_cast<double>(j) / static_cast<double>(n - 1);
            double zr = 0.0;
            double zi = 0.0;
            std::uint16_t count = 0;
            for (int k = 1; k <= MAX_ITER; ++k) {
                double zr2 = zr * zr - zi * zi + x;
                double zi2 = 2.0 * zr * zi + y;
                zr = zr2;
                zi = zi2;
                if (zr * zr + zi * zi > 4.0) {
                    count = static_cast<std::uint16_t>(k);
                    break;
                }
            }
            out[static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + static_cast<std::size_t>(j)] = count;
        }
    }
    return out;
}

static inline std::uint16_t escape_count(double x, double y) {
    double zr = 0.0;
    double zi = 0.0;
    for (int k = 1; k <= MAX_ITER; ++k) {
        double zr2 = zr * zr - zi * zi + x;
        double zi2 = 2.0 * zr * zi + y;
        zr = zr2;
        zi = zi2;
        if (zr * zr + zi * zi > 4.0) {
            return static_cast<std::uint16_t>(k);
        }
    }
    return 0;
}

// Fast version: blocks of rows, OpenMP, conjugate symmetry.
// Only the top half (in counts) is computed; the bottom half is its mirror.
// For a square grid, row n-1-i has y' = -y, and escape counts are identical.
static std::vector<std::uint16_t> compute_fast(int n) {
    int half = (n + 1) / 2;  // rows 0 .. half-1 computed
    std::vector<std::uint16_t> top(static_cast<std::size_t>(half) * static_cast<std::size_t>(n));
    const int BLOCK = 64;
    for (int block_start = 0; block_start < half; block_start += BLOCK) {
        int block_end = block_start + BLOCK;
        if (block_end > half) block_end = half;
#pragma omp parallel for schedule(static)
        for (int i = block_start; i < block_end; ++i) {
            double y = Y_MAX - SPAN * static_cast<double>(i) / static_cast<double>(n - 1);
            std::uint16_t* row = &top[static_cast<std::size_t>(i) * static_cast<std::size_t>(n)];
            for (int j = 0; j < n; ++j) {
                double x = X_MIN + SPAN * static_cast<double>(j) / static_cast<double>(n - 1);
                row[j] = escape_count(x, y);
            }
        }
    }
    std::vector<std::uint16_t> out(static_cast<std::size_t>(n) * static_cast<std::size_t>(n));
    // Copy top half.
    for (int i = 0; i < half; ++i) {
        std::uint16_t* src = &top[static_cast<std::size_t>(i) * static_cast<std::size_t>(n)];
        std::uint16_t* dst = &out[static_cast<std::size_t>(i) * static_cast<std::size_t>(n)];
        for (int j = 0; j < n; ++j) dst[j] = src[j];
    }
    // Mirror bottom half.
    for (int i = half; i < n; ++i) {
        int src_i = n - 1 - i;
        std::uint16_t* src = &top[static_cast<std::size_t>(src_i) * static_cast<std::size_t>(n)];
        std::uint16_t* dst = &out[static_cast<std::size_t>(i) * static_cast<std::size_t>(n)];
        for (int j = 0; j < n; ++j) dst[j] = src[j];
    }
    return out;
}

int main() {
    // Test on small grid: simple vs fast must agree.
    {
        auto simple = compute_simple(60);
        auto fast = compute_fast(60);
        if (simple.size() != fast.size()) {
            std::cerr << "size mismatch\n";
            return 1;
        }
        for (std::size_t k = 0; k < simple.size(); ++k) {
            if (simple[k] != fast[k]) {
                std::cerr << "mismatch at " << k << ": " << static_cast<int>(simple[k])
                          << " vs " << static_cast<int>(fast[k]) << "\n";
                return 1;
            }
        }
    }

    const int N = 2000;
    auto t0 = std::chrono::steady_clock::now();

    // Compute full grid in blocks of rows, writing incrementally.
    // Only the top half of counts is kept (2,000,000 uint16_t = 4 MB);
    // floating-point / complex values are never stored for the whole grid.
    const int HALF = (N + 1) / 2;
    std::vector<std::uint16_t> top(static_cast<std::size_t>(HALF) * static_cast<std::size_t>(N));
    const int BLOCK = 64;
    std::uint64_t zero_count_top = 0;

    for (int block_start = 0; block_start < HALF; block_start += BLOCK) {
        int block_end = block_start + BLOCK;
        if (block_end > HALF) block_end = HALF;
#pragma omp parallel for schedule(static)
        for (int i = block_start; i < block_end; ++i) {
            double y = Y_MAX - SPAN * static_cast<double>(i) / static_cast<double>(N - 1);
            std::uint16_t* row = &top[static_cast<std::size_t>(i) * static_cast<std::size_t>(N)];
            for (int j = 0; j < N; ++j) {
                double x = X_MIN + SPAN * static_cast<double>(j) / static_cast<double>(N - 1);
                row[j] = escape_count(x, y);
            }
        }
        for (int i = block_start; i < block_end; ++i) {
            std::uint16_t* row = &top[static_cast<std::size_t>(i) * static_cast<std::size_t>(N)];
            for (int j = 0; j < N; ++j) {
                if (row[j] == 0) ++zero_count_top;
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double seconds = std::chrono::duration<double>(t1 - t0).count();

    // Total zeros: bottom half mirrors top half (N even, so exactly double).
    std::uint64_t zero_count = zero_count_top * 2;
    double area = static_cast<double>(zero_count) / (static_cast<double>(N) * static_cast<double>(N)) * 6.25;

    {
        std::ofstream out("counts.bin", std::ios::binary);
        if (!out) {
            std::cerr << "cannot open counts.bin\n";
            return 1;
        }
        // Write top half block by block.
        for (int block_start = 0; block_start < HALF; block_start += BLOCK) {
            int block_end = block_start + BLOCK;
            if (block_end > HALF) block_end = HALF;
            for (int i = block_start; i < block_end; ++i) {
                std::uint16_t* row = &top[static_cast<std::size_t>(i) * static_cast<std::size_t>(N)];
                out.write(reinterpret_cast<const char*>(row), static_cast<std::streamsize>(N) * sizeof(std::uint16_t));
            }
        }
        // Write bottom half as mirror, block by block.
        std::vector<std::uint16_t> block_buf(static_cast<std::size_t>(BLOCK) * static_cast<std::size_t>(N));
        for (int block_start = HALF; block_start < N; block_start += BLOCK) {
            int block_end = block_start + BLOCK;
            if (block_end > N) block_end = N;
            for (int i = block_start; i < block_end; ++i) {
                int src_i = N - 1 - i;
                std::uint16_t* src = &top[static_cast<std::size_t>(src_i) * static_cast<std::size_t>(N)];
                std::uint16_t* dst = &block_buf[static_cast<std::size_t>(i - block_start) * static_cast<std::size_t>(N)];
                for (int j = 0; j < N; ++j) dst[j] = src[j];
            }
            out.write(reinterpret_cast<const char*>(block_buf.data()),
                      static_cast<std::streamsize>(block_end - block_start) * static_cast<std::size_t>(N) * sizeof(std::uint16_t));
        }
        if (!out) {
            std::cerr << "write failed\n";
            return 1;
        }
    }

    {
        std::ofstream js("results.json");
        if (!js) {
            std::cerr << "cannot open results.json\n";
            return 1;
        }
        js << "{\"area\": " << area << ", \"seconds\": " << seconds << "}\n";
    }
    return 0;
}
