#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <vector>
#include <chrono>
#include <omp.h>

namespace {
constexpr int kFullRows = 2000;
constexpr int kFullCols = 2000;
constexpr int kMaxIter = 1000;
constexpr int kBlockRows = 64;
constexpr int kTestSize = 60;

double grid_x(int j, int cols) {
    return -2.0 + 2.5 * static_cast<double>(j) / static_cast<double>(cols - 1);
}
double grid_y(int i, int rows) {
    return 1.25 - 2.5 * static_cast<double>(i) / static_cast<double>(rows - 1);
}

// Simple version: plain loops, one point at a time.
std::uint16_t count_simple(double x, double y) {
    double zr = 0.0;
    double zi = 0.0;
    for (int n = 1; n <= kMaxIter; ++n) {
        double zr2 = zr * zr - zi * zi + x;
        double zi2 = 2.0 * zr * zi + y;
        zr = zr2;
        zi = zi2;
        if (zr * zr + zi * zi > 4.0) {
            return static_cast<std::uint16_t>(n);
        }
    }
    return 0;
}

// Fast version: process a whole row in lock-step (batch iteration).
// All points advance one step at a time; escaped points drop out.
// The inner loop over columns is a compiled loop with no per-point
// allocation, and rows are distributed over up to 4 OpenMP threads.
void compute_row_fast(int row, int rows, int cols, const double* xs,
                     std::uint16_t* out) {
    const double y = grid_y(row, rows);
    thread_local std::vector<double> zr;
    thread_local std::vector<double> zi;
    thread_local std::vector<char> active;
    if (static_cast<int>(zr.size()) != cols) {
        zr.assign(cols, 0.0);
        zi.assign(cols, 0.0);
        active.assign(cols, 1);
    }
    for (int j = 0; j < cols; ++j) {
        zr[j] = 0.0;
        zi[j] = 0.0;
        active[j] = 1;
        out[j] = 0;
    }
    bool any_active = true;
    for (int n = 1; n <= kMaxIter && any_active; ++n) {
        any_active = false;
        for (int j = 0; j < cols; ++j) {
            if (!active[j]) {
                continue;
            }
            const double zr2 = zr[j] * zr[j] - zi[j] * zi[j] + xs[j];
            const double zi2 = 2.0 * zr[j] * zi[j] + y;
            zr[j] = zr2;
            zi[j] = zi2;
            if (zr2 * zr2 + zi2 * zi2 > 4.0) {
                out[j] = static_cast<std::uint16_t>(n);
                active[j] = 0;
            } else {
                any_active = true;
            }
        }
    }
}

void test_small_grid() {
    std::vector<std::uint16_t> simple(kTestSize * kTestSize);
    std::vector<std::uint16_t> fast(kTestSize * kTestSize);
    std::vector<double> xs(kTestSize);
    for (int j = 0; j < kTestSize; ++j) {
        xs[j] = grid_x(j, kTestSize);
    }
    for (int i = 0; i < kTestSize; ++i) {
        const double y = grid_y(i, kTestSize);
        for (int j = 0; j < kTestSize; ++j) {
            simple[static_cast<std::size_t>(i) * kTestSize + j] =
                count_simple(xs[j], y);
        }
    }
    for (int i = 0; i < kTestSize; ++i) {
        compute_row_fast(i, kTestSize, kTestSize, xs.data(),
                         &fast[static_cast<std::size_t>(i) * kTestSize]);
    }
    int mismatches = 0;
    for (std::size_t k = 0; k < simple.size(); ++k) {
        if (simple[k] != fast[k]) {
            ++mismatches;
        }
    }
    std::cout << "small grid 60x60 mismatches: " << mismatches << "\n";
    if (mismatches != 0) {
        std::exit(1);
    }
}
} // namespace

int main() {
    test_small_grid();

    std::vector<double> xs(kFullCols);
    for (int j = 0; j < kFullCols; ++j) {
        xs[j] = grid_x(j, kFullCols);
    }
    omp_set_num_threads(4);

    std::ofstream out("counts.bin", std::ios::binary);
    if (!out) {
        std::cerr << "cannot open counts.bin\n";
        return 1;
    }

    long long zero_count = 0;
    const auto start = std::chrono::steady_clock::now();

    for (int block_start = 0; block_start < kFullRows;
         block_start += kBlockRows) {
        const int rows_in_block =
            (block_start + kBlockRows < kFullRows)
                ? kBlockRows
                : kFullRows - block_start;
        std::vector<std::uint16_t> block(
            static_cast<std::size_t>(rows_in_block) * kFullCols);

        #pragma omp parallel for schedule(dynamic, 1) num_threads(4)
        for (int r = 0; r < rows_in_block; ++r) {
            std::uint16_t* row_out =
                &block[static_cast<std::size_t>(r) * kFullCols];
            compute_row_fast(block_start + r, kFullRows, kFullCols,
                             xs.data(), row_out);
        }

        for (const std::uint16_t v : block) {
            if (v == 0) {
                ++zero_count;
            }
        }
        out.write(reinterpret_cast<const char*>(block.data()),
                  static_cast<std::streamsize>(block.size() *
                                              sizeof(std::uint16_t)));
        if (!out) {
            std::cerr << "write to counts.bin failed\n";
            return 1;
        }
    }
    out.close();
    const auto finish = std::chrono::steady_clock::now();
    const double seconds =
        std::chrono::duration<double>(finish - start).count();

    const double area =
        static_cast<double>(zero_count) /
        static_cast<double>(kFullRows * kFullCols) * 6.25;

    std::ofstream json("results.json");
    if (!json) {
        std::cerr << "cannot open results.json\n";
        return 1;
    }
    json << "{\"area\": " << area << ", \"seconds\": " << seconds << "}\n";
    std::cout << "area: " << area << " seconds: " << seconds << "\n";
    return 0;
}
