
// mandel_ref.cpp - simple reference: scalar double loops, 1 thread, 50-row blocks.
// Usage: ./mandel_ref W H MAXITER out.bin [blockrows]
// Result: uint16 array, value = escape iteration (1..MAXITER), 0 = never escaped (in set).
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <chrono>
#include <string>
#include <vector>
#include <algorithm>

int main(int argc, char** argv) {
    if (argc < 5) { std::fprintf(stderr, "usage: %s W H MAXITER out.bin [blockrows]\n", argv[0]); return 1; }
    const int W = std::atoi(argv[1]);
    const int H = std::atoi(argv[2]);
    const int MAXITER = std::atoi(argv[3]);
    const char* out = argv[4];
    const int BLOCK = (argc > 5) ? std::atoi(argv[5]) : 50;

    const double xmin = -2.0, xmax = 0.5, ymin = -1.25, ymax = 1.25;
    const double dx = (xmax - xmin) / W;
    const double dy = (ymax - ymin) / H;

    std::vector<uint16_t> img((size_t)W * (size_t)H);  // 16-bit result, 8 MB at 2000x2000

    auto t0 = std::chrono::steady_clock::now();
    for (int y0 = 0; y0 < H; y0 += BLOCK) {
        const int y1 = std::min(y0 + BLOCK, H);
        for (int y = y0; y < y1; ++y) {
            const double ci = ymin + (y + 0.5) * dy;
            uint16_t* row = &img[(size_t)y * W];
            for (int x = 0; x < W; ++x) {
                const double cr = xmin + (x + 0.5) * dx;
                double zr = 0.0, zi = 0.0;
                int it = 0;
                bool escaped = false;
                while (it < MAXITER) {
                    const double zr2 = zr * zr;
                    const double zi2 = zi * zi;
                    zi = 2.0 * zr * zi + ci;
                    zr = zr2 - zi2 + cr;
                    ++it;
                    if (zr * zr + zi * zi > 4.0) { escaped = true; break; }
                }
                row[x] = escaped ? (uint16_t)it : (uint16_t)0;
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();

    FILE* f = std::fopen(out, "wb");
    if (!f) { std::perror("fopen"); return 1; }
    std::fwrite(img.data(), sizeof(uint16_t), img.size(), f);
    std::fclose(f);
    std::printf("compute time: %.3f s\n", std::chrono::duration<double>(t1 - t0).count());
    return 0;
}
