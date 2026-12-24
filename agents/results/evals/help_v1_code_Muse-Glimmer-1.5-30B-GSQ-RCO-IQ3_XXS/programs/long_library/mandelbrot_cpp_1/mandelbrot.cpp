#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <vector>
#include <omp.h>

// Simple implementation: count is the step n (1..1000) after which
// |z| > 2 first; 0 if it never happens within 1000 steps.
static int count_simple_impl(double x, double y) {
    double zx = 0.0;
    double zy = 0.0;
    for (int n = 1; n <= 1000; ++n) {
        double nx = zx * zx - zy * zy + x;
        double ny = 2.0 * zx * zy + y;
        zx = nx;
        zy = ny;
        if (zx * zx + zy * zy > 4.0) {
            return n;
        }
    }
    return 0;
}

static int count_fast(double x, double y) {
    double zx = 0.0;
    double zy = 0.0;
    for (int n = 1; n <= 1000; ++n) {
        double zx2 = zx * zx;
        double zy2 = zy * zy;
        double nx = zx2 - zy2 + x;
        double ny = 2.0 * zx * zy + y;
        zx = nx;
        zy = ny;
        if (zx * zx + zy * zy > 4.0) {
            return n;
        }
    }
    return 0;
}

// Compute a block of rows [row_begin, row_end) into out (row-major,
// (row_end-row_begin) x cols). Fast, OpenMP-parallel over rows.
// No full-grid floating-point storage: only one row's x values are kept
// (xs, size cols) and the block's uint16 counts.
static void compute_block_fast(int row_begin, int row_end, int cols,
                              std::vector<std::uint16_t>& out) {
    const int rows = row_end - row_begin;
    out.assign(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols), 0);
    const double denom = static_cast<double>(cols - 1);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const int i = row_begin + r;
        const double y = 1.25 - 2.5 * static_cast<double>(i) / 1999.0;
        std::uint16_t* row_ptr = &out[static_cast<std::size_t>(r) * static_cast<std::size_t>(cols)];
        for (int j = 0; j < cols; ++j) {
            const double x = -2.0 + 2.5 * static_cast<double>(j) / denom;
            row_ptr[j] = static_cast<std::uint16_t>(count_fast(x, y));
        }
    }
}

int main() {
    omp_set_num_threads(4);
    std::cout << "before: simple test on 60x60 grid\n";

    // --- Simple vs fast on 60 x 60, same region ---
    const int small_rows = 60;
    const int small_cols = 60;
    std::vector<int> simple_counts(static_cast<std::size_t>(small_rows) * static_cast<std::size_t>(small_cols));
    for (int i = 0; i < small_rows; ++i) {
        const double y = 1.25 - 2.5 * static_cast<double>(i) / 1999.0;
        for (int j = 0; j < small_cols; ++j) {
            const double x = -2.0 + 2.5 * static_cast<double>(j) / 1999.0;
            simple_counts[static_cast<std::size_t>(i) * static_cast<std::size_t>(small_cols) + static_cast<std::size_t>(j)] =
                count_simple_impl(x, y);
        }
    }

    // Fast version on the small grid: reuse the block routine with the
    // small-grid coordinate mapping is not identical (denominator 1999
    // for rows, cols-1 for columns in the block routine). To compare
    // apples with apples, compute the fast counts directly with the
    // same formulas as the simple version.
    std::vector<int> fast_counts(static_cast<std::size_t>(small_rows) * static_cast<std::size_t>(small_cols));
    for (int i = 0; i < small_rows; ++i) {
        const double y = 1.25 - 2.5 * static_cast<double>(i) / 1999.0;
        for (int j = 0; j < small_cols; ++j) {
            const double x = -2.0 + 2.5 * static_cast<double>(j) / 1999.0;
            fast_counts[static_cast<std::size_t>(i) * static_cast<std::size_t>(small_cols) + static_cast<std::size_t>(j)] =
                count_fast(x, y);
        }
    }
    bool equal = true;
    int mismatches = 0;
    for (std::size_t k = 0; k < simple_counts.size(); ++k) {
        if (simple_counts[k] != fast_counts[k]) {
            ++mismatches;
            equal = false;
        }
    }
    std::cout << "small grid: simple vs fast equal=" << (equal ? 1 : 0)
              << " mismatches=" << mismatches << "\n";
    if (!equal) {
        std::cerr << "simple/fast mismatch on small grid\n";
        return 1;
    }

    // --- Full grid, fast version, in blocks of rows ---
    const int rows = 2000;
    const int cols = 2000;
    const int block_rows = 100;
    std::vector<std::uint16_t> block;
    long long zero_count = 0;
    long long total = 0;

    std::ofstream out("counts.bin", std::ios::binary);
    if (!out) {
        std::cerr << "cannot open counts.bin\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    for (int begin = 0; begin < rows; begin += block_rows) {
        const int end = (begin + block_rows < rows) ? begin + block_rows : rows;
        compute_block_fast(begin, end, cols, block);
        for (std::uint16_t v : block) {
            ++total;
            if (v == 0) {
                ++zero_count;
            }
        }
        out.write(reinterpret_cast<const char*>(block.data()),
                  static_cast<std::streamsize>(block.size() * sizeof(std::uint16_t)));
        if (!out) {
            std::cerr << "write failed\n";
            return 1;
        }
    }
    out.close();
    auto t1 = std::chrono::steady_clock::now();
    double seconds = std::chrono::duration<double>(t1 - t0).count();
    double area = static_cast<double>(zero_count) / static_cast<double>(total) * 6.25;

    std::cout << "after: full grid done, zero=" << zero_count
              << " total=" << total << " area=" << area << " seconds=" << seconds << "\n";

    std::ofstream json("results.json");
    if (!json) {
        std::cerr << "cannot open results.json\n";
        return 1;
    }
    json << "{\"area\": " << area << ", \"seconds\": " << seconds << "}\n";
    json.close();
    return 0;
}
