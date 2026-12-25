#include <complex>
#include <cstdint>
#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>
#include <omp.h>

static constexpr int kMaxIter = 1000;
static constexpr int kFullRows = 2000;
static constexpr int kFullCols = 2000;

// Simple version: plain loops with std::complex.
static uint16_t escape_simple(double x, double y) {
    std::complex<double> z(0.0, 0.0);
    std::complex<double> c(x, y);
    for (int n = 1; n <= kMaxIter; ++n) {
        z = z * z + c;
        if (std::abs(z) > 2.0) {
            return static_cast<uint16_t>(n);
        }
    }
    return 0;
}

// Fast version: raw doubles, squared magnitude test (no sqrt), tight loop.
static uint16_t escape_fast(double x, double y) {
    double zr = 0.0;
    double zi = 0.0;
    for (int n = 1; n <= kMaxIter; ++n) {
        double zr2 = zr * zr;
        double zi2 = zi * zi;
        double new_zi = 2.0 * zr * zi + y;
        zr = zr2 - zi2 + x;
        zi = new_zi;
        if (zr * zr + zi * zi > 4.0) {
            return static_cast<uint16_t>(n);
        }
    }
    return 0;
}

static double coord_x(int j, int cols) {
    return -2.0 + 2.5 * static_cast<double>(j) / static_cast<double>(cols - 1);
}

static double coord_y(int i, int rows) {
    return 1.25 - 2.5 * static_cast<double>(i) / static_cast<double>(rows - 1);
}

static bool test_small_grid() {
    const int rows = 60;
    const int cols = 60;
    std::vector<uint16_t> simple(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    std::vector<uint16_t> fast(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    for (int i = 0; i < rows; ++i) {
        double y = coord_y(i, rows);
        for (int j = 0; j < cols; ++j) {
            double x = coord_x(j, cols);
            size_t idx = static_cast<size_t>(i) * static_cast<size_t>(cols) + static_cast<size_t>(j);
            simple[idx] = escape_simple(x, y);
            fast[idx] = escape_fast(x, y);
        }
    }
    for (size_t k = 0; k < simple.size(); ++k) {
        if (simple[k] != fast[k]) {
            std::cerr << "Mismatch at index " << k << ": simple=" << simple[k]
                      << " fast=" << fast[k] << "\n";
            return false;
        }
    }
    std::cout << "Small grid 60x60: simple and fast agree.\n";
    return true;
}

int main() {
    if (!test_small_grid()) {
        return 1;
    }

    // Precompute only the 2000 x-coordinates (small).
    std::vector<double> xs(static_cast<size_t>(kFullCols));
    for (int j = 0; j < kFullCols; ++j) {
        xs[static_cast<size_t>(j)] = coord_x(j, kFullCols);
    }

    omp_set_num_threads(4);

    const int block_rows = 64;
    std::vector<uint16_t> block(static_cast<size_t>(block_rows) * static_cast<size_t>(kFullCols));

    std::ofstream out("counts.bin", std::ios::binary);
    if (!out) {
        std::cerr << "Cannot open counts.bin for writing\n";
        return 1;
    }

    long long zero_count = 0;
    auto start = std::chrono::steady_clock::now();

    for (int block_start = 0; block_start < kFullRows; block_start += block_rows) {
        int rows_in_block = block_rows;
        if (block_start + rows_in_block > kFullRows) {
            rows_in_block = kFullRows - block_start;
        }

        long long block_zeros = 0;
#pragma omp parallel for schedule(static) reduction(+:block_zeros)
        for (int r = 0; r < rows_in_block; ++r) {
            int i = block_start + r;
            double y = coord_y(i, kFullRows);
            uint16_t* row_ptr = &block[static_cast<size_t>(r) * static_cast<size_t>(kFullCols)];
            for (int j = 0; j < kFullCols; ++j) {
                uint16_t v = escape_fast(xs[static_cast<size_t>(j)], y);
                row_ptr[j] = v;
                if (v == 0) {
                    ++block_zeros;
                }
            }
        }
        zero_count += block_zeros;
        // Write only this block (rows_in_block * 2000 uint16 values).
        size_t bytes = static_cast<size_t>(rows_in_block) * static_cast<size_t>(kFullCols) * sizeof(uint16_t);
        out.write(reinterpret_cast<const char*>(block.data()), static_cast<std::streamsize>(bytes));
        if (!out) {
            std::cerr << "Write to counts.bin failed\n";
            return 1;
        }
    }
    out.close();
    if (!out) {
        std::cerr << "Closing counts.bin failed\n";
        return 1;
    }
    auto end = std::chrono::steady_clock::now();
    double seconds = std::chrono::duration<double>(end - start).count();

    double total = static_cast<double>(kFullRows) * static_cast<double>(kFullCols);
    double area = (static_cast<double>(zero_count) / total) * 6.25;

    std::ofstream json("results.json");
    if (!json) {
        std::cerr << "Cannot open results.json for writing\n";
        return 1;
    }
    json << "{\"area\": " << area << ", \"seconds\": " << seconds << "}\n";
    json.close();

    std::cout << "area=" << area << " seconds=" << seconds << "\n";
    return 0;
}
