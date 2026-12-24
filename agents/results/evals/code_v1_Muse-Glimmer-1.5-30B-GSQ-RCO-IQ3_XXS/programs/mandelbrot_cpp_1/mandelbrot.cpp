#include <cstdint>
#include <cstdio>
#include <vector>
#include <chrono>
#include <omp.h>

static uint16_t escape_count(double x, double y, int max_iter) {
    double zx = 0.0, zy = 0.0;
    for (int n = 1; n <= max_iter; ++n) {
        double zx_new = zx * zx - zy * zy + x;
        double zy_new = 2.0 * zx * zy + y;
        zx = zx_new;
        zy = zy_new;
        if (zx * zx + zy * zy > 4.0) return static_cast<uint16_t>(n);
    }
    return 0;
}

static std::vector<uint16_t> compute_simple(int rows, int cols, int max_iter) {
    std::vector<uint16_t> out(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    for (int i = 0; i < rows; ++i) {
        double y = 1.25 - 2.5 * static_cast<double>(i) / (cols - 1.0);
        for (int j = 0; j < cols; ++j) {
            double x = -2.0 + 2.5 * static_cast<double>(j) / (cols - 1.0);
            out[static_cast<size_t>(i) * static_cast<size_t>(cols) + static_cast<size_t>(j)] =
                escape_count(x, y, max_iter);
        }
    }
    return out;
}

// Fast version: parallel over rows (up to 4 threads), plain compiled inner
// loops, row-blocked output so only one block of uint16_t is kept.
static void compute_fast_block(int first_row, int block_rows, int cols, int max_iter,
                              std::vector<uint16_t> &block, std::vector<double> &xs,
                              std::vector<double> &ys) {
    std::vector<uint16_t> &out = block;
    #pragma omp parallel for num_threads(4) schedule(static)
    for (int ri = 0; ri < block_rows; ++ri) {
        int i = first_row + ri;
        double y = ys[static_cast<size_t>(i)];
        uint16_t *row_ptr = &out[static_cast<size_t>(ri) * static_cast<size_t>(cols)];
        for (int j = 0; j < cols; ++j) {
            double x = xs[static_cast<size_t>(j)];
            double zx = 0.0, zy = 0.0;
            uint16_t cnt = 0;
            for (int n = 1; n <= max_iter; ++n) {
                double zx_new = zx * zx - zy * zy + x;
                double zy_new = 2.0 * zx * zy + y;
                zx = zx_new;
                zy = zy_new;
                if (zx * zx + zy * zy > 4.0) { cnt = static_cast<uint16_t>(n); break; }
            }
            row_ptr[j] = cnt;
        }
    }
}

int main() {
    const int MAX_ITER = 1000;
    // Simple vs fast check on 60x60.
    {
        auto simple = compute_simple(60, 60, MAX_ITER);
        std::vector<double> xs(60), ys(60);
        for (int j = 0; j < 60; ++j) xs[static_cast<size_t>(j)] = -2.0 + 2.5 * static_cast<double>(j) / 59.0;
        for (int i = 0; i < 60; ++i) ys[static_cast<size_t>(i)] = 1.25 - 2.5 * static_cast<double>(i) / 59.0;
        std::vector<uint16_t> fast(60 * 60);
        compute_fast_block(0, 60, 60, MAX_ITER, fast, xs, ys);
        if (simple != fast) {
            std::printf("Mismatch on 60x60 test\n");
            return 1;
        }
        std::printf("60x60 simple/fast agree\n");
    }

    const int ROWS = 2000, COLS = 2000;
    std::vector<double> xs(static_cast<size_t>(COLS)), ys(static_cast<size_t>(ROWS));
    for (int j = 0; j < COLS; ++j)
        xs[static_cast<size_t>(j)] = -2.0 + 2.5 * static_cast<double>(j) / 1999.0;
    for (int i = 0; i < ROWS; ++i)
        ys[static_cast<size_t>(i)] = 1.25 - 2.5 * static_cast<double>(i) / 1999.0;

    const int BLOCK = 32;
    std::vector<uint16_t> block(static_cast<size_t>(BLOCK) * static_cast<size_t>(COLS));
    std::FILE *f = std::fopen("counts.bin", "wb");
    if (!f) return 1;
    long long zero_count = 0;
    auto start = std::chrono::steady_clock::now();
    for (int first = 0; first < ROWS; first += BLOCK) {
        int bh = BLOCK;
        if (first + bh > ROWS) bh = ROWS - first;
        block.assign(static_cast<size_t>(bh) * static_cast<size_t>(COLS), 0);
        compute_fast_block(first, bh, COLS, MAX_ITER, block, xs, ys);
        for (size_t k = 0; k < block.size(); ++k) if (block[k] == 0) ++zero_count;
        if (std::fwrite(block.data(), sizeof(uint16_t), block.size(), f) != block.size()) {
            std::fclose(f);
            return 1;
        }
    }
    std::fclose(f);
    auto finish = std::chrono::steady_clock::now();
    double seconds = std::chrono::duration<double>(finish - start).count();
    double area = static_cast<double>(zero_count) / (static_cast<double>(ROWS) * static_cast<double>(COLS)) * 6.25;
    std::FILE *jf = std::fopen("results.json", "w");
    if (!jf) return 1;
    std::fprintf(jf, "{\"area\": %.10f, \"seconds\": %.6f}\n", area, seconds);
    std::fclose(jf);
    std::printf("area=%.6f seconds=%.3f\n", area, seconds);
    return 0;
}
