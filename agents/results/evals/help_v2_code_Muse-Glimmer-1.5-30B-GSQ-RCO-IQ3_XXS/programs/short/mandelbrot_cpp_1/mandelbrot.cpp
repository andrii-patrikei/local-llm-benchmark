#include <cmath>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <fstream>
#include <vector>

static std::uint16_t count_simple(double x, double y) {
    double zr = 0.0;
    double zi = 0.0;
    for (int n = 1; n <= 1000; ++n) {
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

// Fast scalar count: same iteration, plus exact interior tests for the
// main cardioid and the period-2 bulb (points there never escape).
static std::uint16_t count_fast(double x, double y) {
    // Main cardioid: with s = 1 - 4c, interior iff |s|*(|s|-2) < 2*Re(s).
    double a = 1.0 - 4.0 * x;
    double b = -4.0 * y;
    double ms = std::hypot(a, b);
    if (ms * (ms - 2.0) < 2.0 * a) {
        return 0;
    }
    // (No period-2 disk shortcut: that disk is not fully inside the set.)
    double zr = 0.0;
    double zi = 0.0;
    for (int n = 1; n <= 1000; ++n) {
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

int main() {
    // Test simple vs fast on a 60 x 60 grid over the same region.
    for (int i = 0; i < 60; ++i) {
        double y = 1.25 - 2.5 * i / 59.0;
        for (int j = 0; j < 60; ++j) {
            double x = -2.0 + 2.5 * j / 59.0;
            std::uint16_t a = count_simple(x, y);
            std::uint16_t b = count_fast(x, y);
            if (a != b) {
                std::printf("mismatch at %d %d: %u vs %u\n", i, j,
                            static_cast<unsigned>(a),
                            static_cast<unsigned>(b));
                return 1;
            }
        }
    }
    std::printf("60x60 test: simple and fast agree\n");

    const int rows = 2000;
    const int cols = 2000;
    const int block_rows = 64;

    std::vector<std::uint16_t> block(static_cast<std::size_t>(block_rows) * cols);
    std::uint64_t zero_count = 0;
    std::uint64_t total = 0;

    auto start = std::chrono::steady_clock::now();

    std::ofstream out("counts.bin", std::ios::binary);
    if (!out) {
        std::printf("cannot open counts.bin\n");
        return 1;
    }

    for (int block_start = 0; block_start < rows; block_start += block_rows) {
        int block_n = block_rows;
        if (block_start + block_n > rows) {
            block_n = rows - block_start;
        }
#pragma omp parallel for schedule(static)
        for (int i = 0; i < block_n; ++i) {
            double y = 1.25 - 2.5 * (block_start + i) / 1999.0;
            for (int j = 0; j < cols; ++j) {
                double x = -2.0 + 2.5 * j / 1999.0;
                block[static_cast<std::size_t>(i) * cols + j] = count_fast(x, y);
            }
        }
        // Count zeros for this block (single-threaded, cheap).
        for (int k = 0; k < block_n * cols; ++k) {
            if (block[static_cast<std::size_t>(k)] == 0) {
                ++zero_count;
            }
        }
        total += static_cast<std::uint64_t>(block_n) * cols;
        out.write(reinterpret_cast<const char*>(block.data()),
                  static_cast<std::streamsize>(block_n) * cols * 2);
        if (!out) {
            std::printf("write failed\n");
            return 1;
        }
    }
    out.close();

    auto end = std::chrono::steady_clock::now();
    double seconds = std::chrono::duration<double>(end - start).count();
    double area = static_cast<double>(zero_count) / static_cast<double>(total) * 6.25;

    std::ofstream js("results.json");
    if (!js) {
        std::printf("cannot open results.json\n");
        return 1;
    }
    std::printf("{\"area\": %.10f, \"seconds\": %.6f}\n", area, seconds);
    js << "{\"area\": " << area << ", \"seconds\": " << seconds << "}\n";
    js.close();
    std::printf("area=%.6f seconds=%.3f\n", area, seconds);
    return 0;
}
