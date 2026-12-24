// Mandelbrot set: simple version (plain loops) + fast version (OpenMP, <= 4 threads).
//
// Grid: 2000 rows i, 2000 columns j.
//   x = -2 + 2.5 * j / 1999
//   y =  1.25 - 2.5 * i / 1999        (row 0 is the top, y = 1.25)
// Count: start with z = 0, repeat z = z^2 + c. The count is the first step
// n (1..1000) after which |z| > 2. If that never happens, the point is in the
// set and its count is 0.
//
// Output: counts.bin (4,000,000 little-endian uint16 values, row after row)
//         results.json {"area": ..., "seconds": ...}

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

#include <omp.h>

namespace {

constexpr int kFullRows = 2000;
constexpr int kFullCols = 2000;
constexpr int kTestRows = 60;
constexpr int kTestCols = 60;
constexpr int kMaxIter = 1000;
constexpr int kThreads = 4;
constexpr int kBlockRows = 100;

// The grid formulas, written for a grid of n points along one axis.
double grid_x(int j, int n) {
    return -2.0 + 2.5 * static_cast<double>(j) / static_cast<double>(n - 1);
}

double grid_y(int i, int n) {
    return 1.25 - 2.5 * static_cast<double>(i) / static_cast<double>(n - 1);
}

// One point, exactly as specified: no shortcuts, plain iteration.
int count_point(double cx, double cy) {
    double zr = 0.0;
    double zi = 0.0;
    for (int n = 1; n <= kMaxIter; ++n) {
        const double next_zr = zr * zr - zi * zi + cx;
        const double next_zi = 2.0 * zr * zi + cy;
        zr = next_zr;
        zi = next_zi;
        if (zr * zr + zi * zi > 4.0) {
            return n;
        }
    }
    return 0;
}

// Simple version: plain nested loops, single thread.
void simple_grid(int rows, int cols, int nx, int ny, std::vector<uint16_t>& out) {
    out.assign(static_cast<size_t>(rows) * cols, 0);
    for (int i = 0; i < rows; ++i) {
        const double cy = grid_y(i, ny);
        uint16_t* row = out.data() + static_cast<size_t>(i) * cols;
        for (int j = 0; j < cols; ++j) {
            row[j] = static_cast<uint16_t>(count_point(grid_x(j, nx), cy));
        }
    }
}

// Fast version: rows distributed over at most kThreads OpenMP threads.
void fast_grid(int first_row, int rows, int cols, int nx, int ny, std::vector<uint16_t>& out) {
    out.assign(static_cast<size_t>(rows) * cols, 0);
#pragma omp parallel for schedule(static) num_threads(kThreads)
    for (int i = 0; i < rows; ++i) {
        const double cy = grid_y(first_row + i, ny);
        uint16_t* row = out.data() + static_cast<size_t>(i) * cols;
        for (int j = 0; j < cols; ++j) {
            row[j] = static_cast<uint16_t>(count_point(grid_x(j, nx), cy));
        }
    }
}

}  // namespace

int main() {
    // ---- 1. Small grid (60 x 60): simple version vs. fast version ----
    std::vector<uint16_t> simple_counts;
    std::vector<uint16_t> fast_counts;
    simple_grid(kTestRows, kTestCols, kTestCols, kTestRows, simple_counts);
    fast_grid(0, kTestRows, kTestCols, kTestCols, kTestRows, fast_counts);

    bool agree = simple_counts == fast_counts;
    std::printf("small grid %dx%d: simple and fast %s\n", kTestRows, kTestCols,
                agree ? "agree" : "DISAGREE");
    if (!agree) {
        std::size_t bad = 0;
        for (std::size_t k = 0; k < simple_counts.size(); ++k) {
            if (simple_counts[k] != fast_counts[k]) {
                if (bad < 5) {
                    std::printf("  mismatch at %zu: simple=%u fast=%u\n", k,
                                static_cast<unsigned>(simple_counts[k]),
                                static_cast<unsigned>(fast_counts[k]));
                }
                ++bad;
            }
        }
        std::printf("  %zu mismatches\n", bad);
        return 1;
    }

    // ---- 2. Full grid with the fast version, in blocks of rows ----
    std::vector<uint16_t> block;
    block.reserve(static_cast<size_t>(kBlockRows) * kFullCols);
    std::ofstream file("counts.bin", std::ios::binary);
    if (!file) {
        std::fprintf(stderr, "cannot open counts.bin\n");
        return 1;
    }

    long long in_set = 0;
    const auto start = std::chrono::steady_clock::now();
    for (int first_row = 0; first_row < kFullRows; first_row += kBlockRows) {
        const int rows = std::min(kBlockRows, kFullRows - first_row);
        fast_grid(first_row, rows, kFullCols, kFullCols, kFullRows, block);
        file.write(reinterpret_cast<const char*>(block.data()),
                   static_cast<std::streamsize>(block.size()) * sizeof(uint16_t));
        for (const uint16_t v : block) {
            if (v == 0) {
                ++in_set;
            }
        }
    }
    const auto stop = std::chrono::steady_clock::now();
    file.close();
    const double seconds =
        std::chrono::duration<double>(stop - start).count();

    const double total = static_cast<double>(kFullRows) * static_cast<double>(kFullCols);
    const double area = static_cast<double>(in_set) / total * 6.25;

    std::printf("full grid: %lld of %.0f points in the set\n", in_set, total);
    std::printf("area = %.6f, fast version time = %.3f s\n", area, seconds);

    char json[128];
    std::snprintf(json, sizeof(json), "{\"area\": %.10g, \"seconds\": %.3f}\n", area, seconds);
    std::ofstream results("results.json");
    results << json;
    return 0;
}
