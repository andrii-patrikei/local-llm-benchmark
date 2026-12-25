#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <omp.h>

static uint16_t count_simple(double x, double y) {
    double zr = 0.0;
    double zi = 0.0;
    for (int n = 1; n <= 1000; ++n) {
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

// Fast block: rows [i0, i0+nrows), all columns of a total_rows x total_cols grid.
// out is nrows*total_cols counts, row-major.
static void compute_block_fast(int i0, int nrows, int total_rows, int total_cols,
                              std::vector<uint16_t> &out) {
    out.assign(static_cast<size_t>(nrows) * static_cast<size_t>(total_cols), 0);
    const double denom_rows = static_cast<double>(total_rows - 1);
    const double denom_cols = static_cast<double>(total_cols - 1);

#pragma omp parallel
    {
        const int nthreads = omp_get_num_threads();
        const int tid = omp_get_thread_num();
        // Contiguous column chunk for this thread.
        const int j_begin = static_cast<int>((static_cast<long long>(tid) * total_cols) / nthreads);
        const int j_end = static_cast<int>((static_cast<long long>(tid + 1) * total_cols) / nthreads);
        const int chunk = j_end - j_begin;
        if (chunk > 0) {
        const size_t np = static_cast<size_t>(nrows) * static_cast<size_t>(chunk);
        std::vector<double> cx(np);
        std::vector<double> cy(np);
        std::vector<double> zr(np, 0.0);
        std::vector<double> zi(np, 0.0);
        std::vector<char> active(np, 1);
        for (int r = 0; r < nrows; ++r) {
            const double y = 1.25 - 2.5 * static_cast<double>(i0 + r) / denom_rows;
            for (int lj = 0; lj < chunk; ++lj) {
                const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(chunk) + static_cast<size_t>(lj);
                cx[idx] = -2.0 + 2.5 * static_cast<double>(j_begin + lj) / denom_cols;
                cy[idx] = y;
            }
        }
        size_t remaining = np;
        for (int n = 1; n <= 1000 && remaining > 0; ++n) {
            for (size_t idx = 0; idx < np; ++idx) {
                if (!active[idx]) continue;
                const double a = zr[idx];
                const double b = zi[idx];
                const double a2 = a * a;
                const double b2 = b * b;
                const double new_r = a2 - b2 + cx[idx];
                const double new_i = 2.0 * a * b + cy[idx];
                zr[idx] = new_r;
                zi[idx] = new_i;
                if (new_r * new_r + new_i * new_i > 4.0) {
                    active[idx] = 0;
                    --remaining;
                    // Write into out at global row/column position.
                    // Decode idx: row r, local column lj.
                    const int r = static_cast<int>(idx / static_cast<size_t>(chunk));
                    const int lj = static_cast<int>(idx % static_cast<size_t>(chunk));
                    out[static_cast<size_t>(r) * static_cast<size_t>(total_cols) + static_cast<size_t>(j_begin + lj)] =
                        static_cast<uint16_t>(n);
                }
            }
        }
        }
    }
}

int main() {
    omp_set_num_threads(4);
    // Test simple vs fast on a 60x60 grid of the same region.
    const int small = 60;
    std::vector<uint16_t> simple_counts(static_cast<size_t>(small) * static_cast<size_t>(small));
    for (int i = 0; i < small; ++i) {
        const double y = 1.25 - 2.5 * static_cast<double>(i) / (small - 1);
        for (int j = 0; j < small; ++j) {
            const double x = -2.0 + 2.5 * static_cast<double>(j) / (small - 1);
            simple_counts[static_cast<size_t>(i) * static_cast<size_t>(small) + static_cast<size_t>(j)] =
                count_simple(x, y);
        }
    }
    std::vector<uint16_t> fast_counts;
    compute_block_fast(0, small, small, small, fast_counts);
    for (size_t k = 0; k < simple_counts.size(); ++k) {
        if (simple_counts[k] != fast_counts[k]) {
            std::fprintf(stderr, "mismatch at %zu: simple=%u fast=%u\n", k,
                         static_cast<unsigned>(simple_counts[k]), static_cast<unsigned>(fast_counts[k]));
            return 1;
        }
    }
    std::printf("small grid test passed (60x60)\n");

    const int rows = 2000;
    const int cols = 2000;
    // By conjugate symmetry, row i and row 1999-i have identical counts.
    // Compute only the first 1000 rows, in blocks.
    const int half_rows = 1000;
    const int block_rows = 32;
    std::vector<uint16_t> half(static_cast<size_t>(half_rows) * static_cast<size_t>(cols));
    long long zero_half = 0;

    const auto t0 = std::chrono::steady_clock::now();
    for (int i0 = 0; i0 < half_rows; i0 += block_rows) {
        const int cur_rows = (half_rows - i0 < block_rows) ? (half_rows - i0) : block_rows;
        std::vector<uint16_t> block;
        compute_block_fast(i0, cur_rows, rows, cols, block);
        for (int r = 0; r < cur_rows; ++r) {
            for (int j = 0; j < cols; ++j) {
                const uint16_t v = block[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(j)];
                half[static_cast<size_t>(i0 + r) * static_cast<size_t>(cols) + static_cast<size_t>(j)] = v;
                if (v == 0) ++zero_half;
            }
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(t1 - t0).count();

    std::FILE *f = std::fopen("counts.bin", "wb");
    if (!f) {
        std::fprintf(stderr, "cannot open counts.bin\n");
        return 1;
    }
    // First half, then mirrored rows.
    for (int i = 0; i < half_rows; ++i) {
        const uint16_t *row = &half[static_cast<size_t>(i) * static_cast<size_t>(cols)];
        if (std::fwrite(row, sizeof(uint16_t), static_cast<size_t>(cols), f) != static_cast<size_t>(cols)) {
            std::fprintf(stderr, "write failed\n");
            std::fclose(f);
            return 1;
        }
    }
    for (int i = half_rows; i < rows; ++i) {
        const uint16_t *row = &half[static_cast<size_t>(rows - 1 - i) * static_cast<size_t>(cols)];
        if (std::fwrite(row, sizeof(uint16_t), static_cast<size_t>(cols), f) != static_cast<size_t>(cols)) {
            std::fprintf(stderr, "write failed\n");
            std::fclose(f);
            return 1;
        }
    }
    std::fclose(f);

    const double area = (2.0 * static_cast<double>(zero_half) / (static_cast<double>(rows) * static_cast<double>(cols))) * 6.25;
    std::FILE *jf = std::fopen("results.json", "w");
    if (!jf) {
        std::fprintf(stderr, "cannot open results.json\n");
        return 1;
    }
    std::fprintf(jf, "{\"area\": %.6f, \"seconds\": %.6f}\n", area, seconds);
    std::fclose(jf);
    std::printf("area=%.6f seconds=%.6f\n", area, seconds);
    return 0;
}
