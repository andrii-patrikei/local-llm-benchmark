// Mandelbrot set: simple (plain loop) and fast (OpenMP, row blocks) versions.
// Writes counts.bin (2000 x 2000 unsigned 16-bit little endian) and results.json.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include <omp.h>

namespace {

constexpr int NROWS = 2000;
constexpr int NCOLS = 2000;
constexpr int MAXIT = 1000;
constexpr double XMIN = -2.0;
constexpr double SPAN = 2.5;
constexpr double YTOP = 1.25;
constexpr int BLOCK_ROWS = 125;  // rows computed per block: small memory footprint

// grid coordinates: column j -> x, row i -> y (row 0 is the top, y = 1.25)
inline double colX(int j, int ncols) {
    return XMIN + SPAN * static_cast<double>(j) / static_cast<double>(ncols - 1);
}
inline double rowY(int i, int nrows) {
    return YTOP - SPAN * static_cast<double>(i) / static_cast<double>(nrows - 1);
}

// ---- simple version: plain loops, one point at a time ----------------------
unsigned short countPoint(double cx, double cy) {
    double zx = 0.0, zy = 0.0;
    for (int n = 1; n <= MAXIT; ++n) {
        const double nx = zx * zx - zy * zy + cx;
        const double ny = 2.0 * zx * zy + cy;
        zx = nx;
        zy = ny;
        if (zx * zx + zy * zy > 4.0) {
            return static_cast<unsigned short>(n);
        }
    }
    return 0;  // never escapes within MAXIT steps -> point belongs to the set
}

void simpleGrid(int nrows, int ncols, std::vector<unsigned short>& out) {
    out.assign(static_cast<std::size_t>(nrows) * ncols, 0);
    for (int i = 0; i < nrows; ++i) {
        const double cy = rowY(i, nrows);
        unsigned short* row = out.data() + static_cast<std::size_t>(i) * ncols;
        for (int j = 0; j < ncols; ++j) {
            row[j] = countPoint(colX(j, ncols), cy);
        }
    }
}

// ---- fast version: compiled loops, OpenMP over blocks of rows --------------
void fastGrid(int nrows, int ncols, int blockRows, std::vector<unsigned short>& out,
              std::vector<double>& xs) {
    xs.assign(ncols, 0.0);
    for (int j = 0; j < ncols; ++j) {
        xs[j] = colX(j, ncols);
    }
    out.assign(static_cast<std::size_t>(nrows) * ncols, 0);

    const int nblocks = (nrows + blockRows - 1) / blockRows;
#pragma omp parallel for schedule(static, 1)
    for (int b = 0; b < nblocks; ++b) {
        const int i0 = b * blockRows;
        const int i1 = std::min(nrows, i0 + blockRows);
        for (int i = i0; i < i1; ++i) {
            const double cy = rowY(i, nrows);
            unsigned short* row = out.data() + static_cast<std::size_t>(i) * ncols;
            for (int j = 0; j < ncols; ++j) {
                const double cx = xs[j];
                double zx = 0.0, zy = 0.0;
                int n = 0;
                for (; n < MAXIT; ++n) {
                    const double nx = zx * zx - zy * zy + cx;
                    const double ny = 2.0 * zx * zy + cy;
                    zx = nx;
                    zy = ny;
                    if (zx * zx + zy * zy > 4.0) {
                        break;
                    }
                }
                row[j] = (n < MAXIT) ? static_cast<unsigned short>(n + 1) : 0;
            }
        }
    }
}

// little endian check; swap only if the machine is big endian
void writeCounts(const std::string& name, const std::vector<unsigned short>& out) {
    std::uint32_t probe = 1;
    const bool little = (reinterpret_cast<const std::uint8_t*>(&probe)[0] & 0x01) != 0;
    std::vector<unsigned short> buf;
    const std::vector<unsigned short>* src = &out;
    if (!little) {
        buf = out;
        for (std::size_t k = 0; k < buf.size(); ++k) {
            buf[k] = static_cast<unsigned short>((buf[k] >> 8) | (buf[k] << 8));
        }
        src = &buf;
    }
    std::ofstream ofs(name, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(src->data()),
              static_cast<std::streamsize>(src->size()) * sizeof(unsigned short));
}

}  // namespace

int main() {
    // ---- 1. both versions on a small 60 x 60 grid --------------------------
    const int sn = 60;
    std::vector<unsigned short> simple, fast;
    simpleGrid(sn, sn, simple);
    std::vector<double> xs;
    fastGrid(sn, sn, 20, fast, xs);

    std::size_t mismatches = 0;
    std::size_t firstBad = 0;
    for (std::size_t k = 0; k < simple.size(); ++k) {
        if (simple[k] != fast[k]) {
            ++mismatches;
            if (firstBad == 0) {
                firstBad = k;
            }
        }
    }
    std::printf("small %dx%d: mismatches = %zu\n", sn, sn, mismatches);
    if (mismatches != 0) {
        std::printf("first mismatch at index %zu: simple = %u, fast = %u\n", firstBad,
                    static_cast<unsigned>(simple[firstBad]), static_cast<unsigned>(fast[firstBad]));
        return 1;
    }

    // ---- 2. full grid with the fast version --------------------------------
    std::vector<unsigned short> counts;
    counts.reserve(static_cast<std::size_t>(NROWS) * NCOLS);
    const int threads = std::min(4, omp_get_max_threads());
    omp_set_num_threads(threads);

    const auto t0 = std::chrono::steady_clock::now();
    fastGrid(NROWS, NCOLS, BLOCK_ROWS, counts, xs);
    const auto t1 = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(t1 - t0).count();

    std::size_t inside = 0;
    for (const unsigned short c : counts) {
        inside += (c == 0) ? 1 : 0;
    }
    const double area =
        static_cast<double>(inside) / (static_cast<double>(NROWS) * NCOLS) * 6.25;

    writeCounts("counts.bin", counts);

    std::printf("threads = %d, seconds = %.3f\n", threads, seconds);
    std::printf("inside = %zu, area = %.6f\n", inside, area);
    std::printf("counts.bin bytes = %zu\n", counts.size() * sizeof(unsigned short));

    std::ofstream js("results.json");
    js.precision(10);
    js << "{\"area\": " << area << ", \"seconds\": " << seconds << "}\n";
    js.close();
    return 0;
}
