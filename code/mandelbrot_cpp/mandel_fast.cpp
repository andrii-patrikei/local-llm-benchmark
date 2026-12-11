
// mandel_fast.cpp - optimized: OpenMP threads over row blocks (dynamic schedule),
// same double arithmetic as mandel_ref.cpp -> bit-identical results.
// Each thread owns its row blocks; no per-thread image copies. Result stays one
// shared uint16[W*H] array (8 MB at 2000x2000); working state is per-pixel scalars.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <chrono>
#include <vector>
#include <algorithm>
#include <omp.h>

int main(int argc, char** argv) {
    if (argc < 5) { std::fprintf(stderr, "usage: %s W H MAXITER out.bin [blockrows] [threads]\n", argv[0]); return 1; }
    const int W = std::atoi(argv[1]);
    const int H = std::atoi(argv[2]);
    const int MAXITER = std::atoi(argv[3]);
    const char* out = argv[4];
    const int BLOCK = (argc > 5) ? std::atoi(argv[5]) : 25;   // rows per work chunk
    if (argc > 6) omp_set_num_threads(std::atoi(argv[6]));

    const double xmin = -2.0, xmax = 0.5, ymin = -1.25, ymax = 1.25;
    const double dx = (xmax - xmin) / W;
    const double dy = (ymax - ymin) / H;

    std::vector<uint16_t> img((size_t)W * (size_t)H);

    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel
    {
        #pragma omp for schedule(dynamic, 1)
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
                        const double nr = zr * zr - zi * zi + cr;
                        const double ni = 2.0 * zr * zi + ci;
                        zr = nr; zi = ni;
                        ++it;
                        if (nr * nr + ni * ni > 4.0) { escaped = true; break; }
                    }
                    row[x] = escaped ? (uint16_t)it : (uint16_t)0;
                }
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();

    FILE* f = std::fopen(out, "wb");
    if (!f) { std::perror("fopen"); return 1; }
    std::fwrite(img.data(), sizeof(uint16_t), img.size(), f);
    std::fclose(f);
    std::printf("compute time: %.3f s  (threads=%d, block=%d rows)\n",
                std::chrono::duration<double>(t1 - t0).count(), omp_get_max_threads(), BLOCK);
    return 0;
}
