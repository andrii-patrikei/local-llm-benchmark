#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#include <omp.h>

static constexpr int MAX_ITER = 1000;

// Simple per-point count, plain loops, double precision.
static uint16_t count_simple(double x, double y) {
    double zr = 0.0;
    double zi = 0.0;
    for (int n = 1; n <= MAX_ITER; ++n) {
        double zr2 = zr * zr;
        double zi2 = zi * zi;
        double new_zr = zr2 - zi2 + x;
        double new_zi = 2.0 * zr * zi + y;
        zr = new_zr;
        zi = new_zi;
        if (zr * zr + zi * zi > 4.0) {
            return static_cast<uint16_t>(n);
        }
    }
    return 0;
}

// Fast per-point count. Same iteration, with the mathematically exact
// interior tests for the main cardioid and the period-2 bulb (points
// in either are in the Mandelbrot set, so their count is 0).
// The iteration order / escape test matches count_simple exactly.
static inline uint16_t count_fast(double x, double y) {
    // Period-2 bulb: disc centred at -1, radius 1/4.
    double dx = x + 1.0;
    if (dx * dx + y * y <= 0.0625) {
        return 0;
    }
    // Main cardioid.
    double q = (x - 0.25) * (x - 0.25) + y * y;
    if (q * (q + (x - 0.25)) <= 0.25 * y * y) {
        return 0;
    }
    double zr = 0.0;
    double zi = 0.0;
    for (int n = 1; n <= MAX_ITER; ++n) {
        double zr2 = zr * zr;
        double zi2 = zi * zi;
        double new_zr = zr2 - zi2 + x;
        double new_zi = 2.0 * zr * zi + y;
        zr = new_zr;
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

static std::vector<uint16_t> compute_simple(int rows, int cols) {
    std::vector<uint16_t> out(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    for (int i = 0; i < rows; ++i) {
        double y = coord_y(i, rows);
        for (int j = 0; j < cols; ++j) {
            out[static_cast<size_t>(i) * static_cast<size_t>(cols) + static_cast<size_t>(j)] =
                count_simple(coord_x(j, cols), y);
        }
    }
    return out;
}

static std::vector<uint16_t> compute_fast_small(int rows, int cols) {
    std::vector<uint16_t> out(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    #pragma omp parallel for num_threads(4) schedule(static)
    for (int i = 0; i < rows; ++i) {
        double y = coord_y(i, rows);
        uint16_t* row_ptr = &out[static_cast<size_t>(i) * static_cast<size_t>(cols)];
        for (int j = 0; j < cols; ++j) {
            row_ptr[j] = count_fast(coord_x(j, cols), y);
        }
    }
    return out;
}

int main() {
    // Test simple vs fast on a small grid.
    const int test_rows = 60;
    const int test_cols = 60;
    std::vector<uint16_t> simple = compute_simple(test_rows, test_cols);
    std::vector<uint16_t> fast = compute_fast_small(test_rows, test_cols);
    if (simple.size() != fast.size()) {
        std::fprintf(stderr, "size mismatch\n");
        return 1;
    }
    for (size_t k = 0; k < simple.size(); ++k) {
        if (simple[k] != fast[k]) {
            std::fprintf(stderr, "mismatch at %zu: simple=%u fast=%u\n", k,
                         static_cast<unsigned>(simple[k]),
                         static_cast<unsigned>(fast[k]));
            return 1;
        }
    }
    std::printf("simple vs fast agree on %dx%d grid\n", test_rows, test_cols);

    const int rows = 2000;
    const int cols = 2000;
    const int block_rows = 100; // keep memory well under 1 GB

    std::FILE* file = std::fopen("counts.bin", "wb");
    if (file == nullptr) {
        std::fprintf(stderr, "cannot open counts.bin\n");
        return 1;
    }

    std::vector<uint16_t> block(static_cast<size_t>(block_rows) * static_cast<size_t>(cols));
    long long zero_count = 0;

    auto start = std::chrono::steady_clock::now();
    for (int block_start = 0; block_start < rows; block_start += block_rows) {
        int cur_rows = block_rows;
        if (block_start + cur_rows > rows) {
            cur_rows = rows - block_start;
        }
        // Compute one block of rows, in parallel.
        #pragma omp parallel for num_threads(4) schedule(static)
        for (int r = 0; r < cur_rows; ++r) {
            int i = block_start + r;
            double y = coord_y(i, rows);
            uint16_t* row_ptr = &block[static_cast<size_t>(r) * static_cast<size_t>(cols)];
            for (int j = 0; j < cols; ++j) {
                row_ptr[j] = count_fast(coord_x(j, cols), y);
            }
        }
        // Count zeros in this block (single-threaded scan is cheap).
        for (int r = 0; r < cur_rows; ++r) {
            const uint16_t* row_ptr = &block[static_cast<size_t>(r) * static_cast<size_t>(cols)];
            for (int j = 0; j < cols; ++j) {
                if (row_ptr[j] == 0) {
                    ++zero_count;
                }
            }
        }
        size_t bytes = static_cast<size_t>(cur_rows) * static_cast<size_t>(cols) * sizeof(uint16_t);
        if (std::fwrite(block.data(), 1, bytes, file) != bytes) {
            std::fprintf(stderr, "write failed\n");
            std::fclose(file);
            return 1;
        }
    }
    auto end = std::chrono::steady_clock::now();
    std::fclose(file);
    double seconds = std::chrono::duration<double>(end - start).count();

    double area = static_cast<double>(zero_count) * 6.25 / (static_cast<double>(rows) * static_cast<double>(cols));
    std::FILE* jf = std::fopen("results.json", "w");
    if (jf == nullptr) {
        std::fprintf(stderr, "cannot open results.json\n");
        return 1;
    }
    std::fprintf(jf, "{\"area\": %.10g, \"seconds\": %.10g}\n", area, seconds);
    std::fclose(jf);
    std::printf("area=%.10g seconds=%.10g\n", area, seconds);
    return 0;
}
