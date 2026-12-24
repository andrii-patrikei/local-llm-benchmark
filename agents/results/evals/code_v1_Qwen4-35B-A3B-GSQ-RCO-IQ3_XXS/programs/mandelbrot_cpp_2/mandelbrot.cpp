// Mandelbrot set counts: simple (plain loops) and fast (OpenMP) versions.
// Only the C++ standard library and OpenMP are used.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include <omp.h>

namespace {

constexpr int kSimpleRows = 60;
constexpr int kSimpleCols = 60;
constexpr int kFullRows = 2000;
constexpr int kFullCols = 2000;
constexpr int kMaxIter = 1000;
constexpr int kBlockRows = 100;   // rows handled at a time in the fast version

// Point of the grid: row i, column j.
inline double pointX(int j, int cols) {
    return -2.0 + 2.5 * static_cast<double>(j) / static_cast<double>(cols - 1);
}
inline double pointY(int i, int rows) {
    return 1.25 - 2.5 * static_cast<double>(i) / static_cast<double>(rows - 1);
}

// Number of steps until |z| > 2, 0 when the point stays bounded within kMaxIter.
// Step n means z has been replaced by z^2 + c n times, so the test comes after
// the update.
int countSimple(double x, double y) {
    double zr = 0.0;
    double zi = 0.0;
    for (int n = 1; n <= kMaxIter; ++n) {
        double zr2 = zr * zr;
        double zi2 = zi * zi;
        zi = 2.0 * zr * zi + y;
        zr = zr2 - zi2 + x;
        if (zr * zr + zi * zi > 4.0) {
            return n;
        }
    }
    return 0;
}

// Same iteration in a form the compiler turns into straight-line code (fast version).
inline int countFast(double x, double y) {
    double zr = 0.0;
    double zi = 0.0;
    for (int n = 1; n <= kMaxIter; ++n) {
        double zr2 = zr * zr;
        double zi2 = zi * zi;
        double nzr = zr2 - zi2 + x;
        double nzi = 2.0 * zr * zi + y;
        zr = nzr;
        zi = nzi;
        if (nzr * nzr + nzi * nzi > 4.0) {
            return n;
        }
    }
    return 0;
}

// Simple version for the small test grid, plain nested loops.
std::vector<std::uint16_t> computeSimple(int rows, int cols) {
    std::vector<std::uint16_t> out(static_cast<size_t>(rows) * cols);
    for (int i = 0; i < rows; ++i) {
        double y = pointY(i, rows);
        for (int j = 0; j < cols; ++j) {
            double x = pointX(j, cols);
            out[static_cast<size_t>(i) * cols + j] =
                static_cast<std::uint16_t>(countSimple(x, y));
        }
    }
    return out;
}

// Fast version for the whole grid: row blocks, up to four threads.
std::vector<std::uint16_t> computeFast(int rows, int cols) {
    std::vector<std::uint16_t> out(static_cast<size_t>(rows) * cols, 0);
    const int threads = 4;
    const int nBlocks = (rows + kBlockRows - 1) / kBlockRows;
    #pragma omp parallel num_threads(threads)
    {
        std::vector<double> xs(cols);
        for (int j = 0; j < cols; ++j) {
            xs[j] = pointX(j, cols);
        }
        #pragma omp for schedule(static)
        for (int block = 0; block < nBlocks; ++block) {
            const int i0 = block * kBlockRows;
            const int i1 = (i0 + kBlockRows < rows) ? i0 + kBlockRows : rows;
            for (int i = i0; i < i1; ++i) {
                const double y = pointY(i, rows);
                std::uint16_t *row = out.data() + static_cast<size_t>(i) * cols;
                for (int j = 0; j < cols; ++j) {
                    row[j] = static_cast<std::uint16_t>(countFast(xs[j], y));
                }
            }
        }
    }
    return out;
}

bool sameCounts(const std::vector<std::uint16_t> &a,
                const std::vector<std::uint16_t> &b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t k = 0; k < a.size(); ++k) {
        if (a[k] != b[k]) {
            std::printf("mismatch at %zu: %u vs %u\n", k,
                        static_cast<unsigned>(a[k]), static_cast<unsigned>(b[k]));
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    // Step 3: check both versions on the small grid.
    const std::vector<std::uint16_t> smallSimple = computeSimple(kSimpleRows, kSimpleCols);
    const std::vector<std::uint16_t> smallFast = computeFast(kSimpleRows, kSimpleCols);
    if (!sameCounts(smallSimple, smallFast)) {
        std::fprintf(stderr, "simple and fast versions differ\n");
        return 1;
    }
    std::printf("small grid: both versions agree on %d x %d points\n",
                kSimpleRows, kSimpleCols);

    // Step 4: full grid with the fast version, timed.
    std::vector<std::uint16_t> counts;
    double seconds = 0.0;
    {
        auto t0 = std::chrono::steady_clock::now();
        counts = computeFast(kFullRows, kFullCols);
        auto t1 = std::chrono::steady_clock::now();
        seconds = std::chrono::duration<double>(t1 - t0).count();
    }

    // Step 5: write counts.bin.
    std::ofstream bin("counts.bin", std::ios::binary);
    if (!bin) {
        std::fprintf(stderr, "cannot open counts.bin\n");
        return 1;
    }
    bin.write(reinterpret_cast<const char *>(counts.data()),
              static_cast<std::streamsize>(counts.size() * sizeof(std::uint16_t)));
    bin.close();
    if (!bin) {
        std::fprintf(stderr, "writing counts.bin failed\n");
        return 1;
    }

    // Area: share of points in the set times 6.25.
    size_t inside = 0;
    for (std::uint16_t c : counts) {
        if (c == 0) {
            ++inside;
        }
    }
    const double area = 6.25 * static_cast<double>(inside) /
                        static_cast<double>(counts.size());

    std::string json = "{\"area\": " + std::to_string(area) +
                       ", \"seconds\": " + std::to_string(seconds) + "}\n";
    std::ofstream res("results.json");
    res << json;
    res.close();

    std::printf("full grid: %zu points, inside %zu, area %.6f, %.2f s\n",
                counts.size(), inside, area, seconds);
    return 0;
}