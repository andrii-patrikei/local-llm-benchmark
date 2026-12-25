#include <cstdint>
#include <cstdio>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

static std::uint16_t count_simple(double x, double y) {
    double zx = 0.0;
    double zy = 0.0;
    for (int n = 1; n <= 1000; ++n) {
        double zx_new = zx * zx - zy * zy + x;
        double zy_new = 2.0 * zx * zy + y;
        zx = zx_new;
        zy = zy_new;
        if (zx * zx + zy * zy > 4.0) {
            return static_cast<std::uint16_t>(n);
        }
    }
    return 0;
}

static inline std::uint16_t count_fast(double x, double y) {
    double zx = 0.0;
    double zy = 0.0;
    for (int n = 1; n <= 1000; ++n) {
        double x2 = zx * zx;
        double y2 = zy * zy;
        double zy_new = 2.0 * zx * zy + y;
        double zx_new = x2 - y2 + x;
        zx = zx_new;
        zy = zy_new;
        if (zx * zx + zy * zy > 4.0) {
            return static_cast<std::uint16_t>(n);
        }
    }
    return 0;
}

int main() {
    const int small_n = 60;
    std::vector<std::uint16_t> simple(static_cast<std::size_t>(small_n) * small_n);
    std::vector<std::uint16_t> fast(static_cast<std::size_t>(small_n) * small_n);
    for (int i = 0; i < small_n; ++i) {
        double y = 1.25 - 2.5 * static_cast<double>(i) / (small_n - 1);
        for (int j = 0; j < small_n; ++j) {
            double x = -2.0 + 2.5 * static_cast<double>(j) / (small_n - 1);
            simple[static_cast<std::size_t>(i) * small_n + j] = count_simple(x, y);
            fast[static_cast<std::size_t>(i) * small_n + j] = count_fast(x, y);
        }
    }
    for (int k = 0; k < small_n * small_n; ++k) {
        if (simple[k] != fast[k]) {
            std::fprintf(stderr, "Mismatch at %d: simple=%u fast=%u\n", k,
                         static_cast<unsigned>(simple[k]),
                         static_cast<unsigned>(fast[k]));
            return 1;
        }
    }
    std::printf("Small grid 60x60: simple and fast agree.\n");

    const int rows = 2000;
    const int cols = 2000;
    const int block_rows = 32;

    auto start = std::chrono::steady_clock::now();

    std::ofstream out("counts.bin", std::ios::binary);
    if (!out) {
        std::fprintf(stderr, "Cannot open counts.bin\n");
        return 1;
    }

    std::uint64_t zero_count = 0;
    std::vector<std::uint16_t> block(static_cast<std::size_t>(block_rows) * cols);

    for (int block_start = 0; block_start < rows; block_start += block_rows) {
        int cur_rows = block_rows;
        if (block_start + cur_rows > rows) cur_rows = rows - block_start;
#pragma omp parallel for num_threads(4) schedule(static)
        for (int ri = 0; ri < cur_rows; ++ri) {
            int i = block_start + ri;
            double y = 1.25 - 2.5 * static_cast<double>(i) / 1999.0;
            std::uint16_t* row_ptr = &block[static_cast<std::size_t>(ri) * cols];
            for (int j = 0; j < cols; ++j) {
                double x = -2.0 + 2.5 * static_cast<double>(j) / 1999.0;
                row_ptr[j] = count_fast(x, y);
            }
        }
        for (int k = 0; k < cur_rows * cols; ++k) {
            if (block[k] == 0) ++zero_count;
        }
        out.write(reinterpret_cast<const char*>(block.data()),
                  static_cast<std::streamsize>(cur_rows) *
                      static_cast<std::streamsize>(cols) * sizeof(std::uint16_t));
        if (!out) {
            std::fprintf(stderr, "Write failed\n");
            return 1;
        }
    }
    out.close();
    auto end = std::chrono::steady_clock::now();
    double seconds = std::chrono::duration<double>(end - start).count();
    double area = static_cast<double>(zero_count) /
                  (static_cast<double>(rows) * static_cast<double>(cols)) * 6.25;

    std::ofstream js("results.json");
    if (!js) {
        std::fprintf(stderr, "Cannot open results.json\n");
        return 1;
    }
    std::cout << "area=" << std::fixed << std::setprecision(10) << area
              << " seconds=" << std::fixed << std::setprecision(6) << seconds
              << " zero=" << zero_count << '\n';
    js << "{\"area\": " << std::fixed << std::setprecision(10) << area
       << ", \"seconds\": " << std::fixed << std::setprecision(6) << seconds
       << "}\n";
    return 0;
}
