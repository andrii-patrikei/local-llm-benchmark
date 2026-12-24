#include <cstdint>
#include <cstdio>
#include <chrono>
#include <vector>
#include <omp.h>
#include <iostream>
#include <iomanip>
#include <fstream>

static inline std::uint16_t count_point(double x, double y) {
    double zr = 0.0;
    double zi = 0.0;
    for (int n = 1; n <= 1000; ++n) {
        double zr_new = zr * zr - zi * zi + x;
        double zi_new = 2.0 * zr * zi + y;
        zr = zr_new;
        zi = zi_new;
        if (zr * zr + zi * zi > 4.0) {
            return static_cast<std::uint16_t>(n);
        }
    }
    return 0;
}

// Simple version: plain loops, no symmetry, no threads.
static std::vector<std::uint16_t> grid_simple(int N) {
    std::vector<std::uint16_t> out(static_cast<std::size_t>(N) * static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        double y = 1.25 - 2.5 * static_cast<double>(i) / static_cast<double>(N - 1);
        for (int j = 0; j < N; ++j) {
            double x = -2.0 + 2.5 * static_cast<double>(j) / static_cast<double>(N - 1);
            out[static_cast<std::size_t>(i) * static_cast<std::size_t>(N) + static_cast<std::size_t>(j)] = count_point(x, y);
        }
    }
    return out;
}

// Fast version: one row. Uses conjugate symmetry: row i and row N-1-i have
// y values that are negatives of each other, so their counts are identical.
// The caller passes the canonical (first-half) row index.
static inline void compute_row_fast(int i, int N, std::uint16_t* row) {
    double y = 1.25 - 2.5 * static_cast<double>(i) / static_cast<double>(N - 1);
    for (int j = 0; j < N; ++j) {
        double x = -2.0 + 2.5 * static_cast<double>(j) / static_cast<double>(N - 1);
        row[j] = count_point(x, y);
    }
}

static std::vector<std::uint16_t> grid_fast(int N) {
    std::vector<std::uint16_t> out(static_cast<std::size_t>(N) * static_cast<std::size_t>(N));
    // Compute each row, using symmetry to reuse the first-half row.
    #pragma omp parallel num_threads(4)
    {
        std::vector<std::uint16_t> tmp(static_cast<std::size_t>(N));
        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            int src = (i <= (N - 1) / 2) ? i : (N - 1 - i);
            compute_row_fast(src, N, tmp.data());
            std::uint16_t* dst = &out[static_cast<std::size_t>(i) * static_cast<std::size_t>(N)];
            for (int j = 0; j < N; ++j) dst[j] = tmp[static_cast<std::size_t>(j)];
        }
    }
    return out;
}

int main() {
    // Test simple vs fast on a small grid.
    const int testN = 60;
    std::vector<std::uint16_t> simple = grid_simple(testN);
    std::vector<std::uint16_t> fast = grid_fast(testN);
    if (simple.size() != fast.size()) {
        std::cerr << "size mismatch\n";
        return 1;
    }
    for (std::size_t k = 0; k < simple.size(); ++k) {
        if (simple[k] != fast[k]) {
            std::cerr << "mismatch at " << k << ": " << static_cast<int>(simple[k]) << " vs " << static_cast<int>(fast[k]) << "\n";
            return 1;
        }
    }
    std::cout << "small grid test passed (" << testN << "x" << testN << ")\n";

    const int N = 2000;
    const int half = N / 2; // 1000 canonical rows
    const int blockRows = 64;

    auto t0 = std::chrono::steady_clock::now();

    // Keep only the first half as uint16_t (4 MB) plus one block buffer.
    // No 2000x2000 floating-point/complex array is ever held.
    std::vector<std::uint16_t> firstHalf(static_cast<std::size_t>(half) * static_cast<std::size_t>(N));
    std::vector<std::uint16_t> block(static_cast<std::size_t>(blockRows) * static_cast<std::size_t>(N));

    std::FILE* f = std::fopen("counts.bin", "wb");
    if (!f) {
        std::cerr << "cannot open counts.bin\n";
        return 1;
    }

    long long zeroCountHalf = 0;
    for (int blockStart = 0; blockStart < half; blockStart += blockRows) {
        int rows = blockRows;
        if (blockStart + rows > half) rows = half - blockStart;

        #pragma omp parallel num_threads(4)
        {
            #pragma omp for schedule(static)
            for (int r = 0; r < rows; ++r) {
                int i = blockStart + r;
                std::uint16_t* dst = &block[static_cast<std::size_t>(r) * static_cast<std::size_t>(N)];
                compute_row_fast(i, N, dst);
            }
        }

        // Copy block into firstHalf and write it out.
        for (int r = 0; r < rows; ++r) {
            std::uint16_t* src = &block[static_cast<std::size_t>(r) * static_cast<std::size_t>(N)];
            std::uint16_t* dst = &firstHalf[static_cast<std::size_t>(blockStart + r) * static_cast<std::size_t>(N)];
            for (int j = 0; j < N; ++j) {
                dst[j] = src[j];
                if (src[j] == 0) ++zeroCountHalf;
            }
            if (std::fwrite(src, sizeof(std::uint16_t), static_cast<std::size_t>(N), f) != static_cast<std::size_t>(N)) {
                std::cerr << "write failed\n";
                std::fclose(f);
                return 1;
            }
        }
    }

    // Second half: mirror rows (counts identical by conjugate symmetry).
    for (int i = half; i < N; ++i) {
        int srcRow = N - 1 - i;
        std::uint16_t* src = &firstHalf[static_cast<std::size_t>(srcRow) * static_cast<std::size_t>(N)];
        if (std::fwrite(src, sizeof(std::uint16_t), static_cast<std::size_t>(N), f) != static_cast<std::size_t>(N)) {
            std::cerr << "write failed\n";
            std::fclose(f);
            return 1;
        }
    }
    std::fclose(f);

    auto t1 = std::chrono::steady_clock::now();
    double seconds = std::chrono::duration<double>(t1 - t0).count();

    long long totalZeros = 2 * zeroCountHalf; // symmetric pairs
    double area = static_cast<double>(totalZeros) / (static_cast<double>(N) * static_cast<double>(N)) * 6.25;

    std::ofstream out("results.json");
    if (!out) {
        std::cerr << "cannot open results.json\n";
        return 1;
    }
    out << std::setprecision(10) << std::fixed;
    out << "{\"area\": " << area << ", \"seconds\": " << seconds << "}\n";
    out.close();

    std::cout << "area=" << area << " seconds=" << seconds << "\n";
    return 0;
}
