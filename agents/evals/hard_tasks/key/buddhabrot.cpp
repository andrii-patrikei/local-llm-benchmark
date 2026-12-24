// Three maps of the visits, one set of maps for every thread.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <vector>

const int SIZE = 400, STEPS = 5000, LIMITS[3] = {50, 500, 5000};

int main() {
    std::vector<uint32_t> maps(3 * SIZE * SIZE, 0);
    long long starts[3] = {0, 0, 0};
#pragma omp parallel
    {
        std::vector<uint32_t> own(maps.size(), 0);
        std::vector<double> path(2 * STEPS);
        long long mine[3] = {0, 0, 0};
#pragma omp for schedule(dynamic, 8)
        for (int k = -1024; k < 1024; ++k) {
            const double y = (k + 0.5) / 512;
            for (int j = 0; j < 2048; ++j) {
                const double x = -2 + (j + 0.5) / 512;
                double re = 0, im = 0;
                int end = 0;
                for (int n = 1; n <= STEPS && !end; ++n) {
                    const double t = re * re - im * im + x;
                    im = 2 * re * im + y;
                    re = t;
                    path[2 * n - 2] = re;
                    path[2 * n - 1] = im;
                    if (re * re + im * im > 4) end = n;
                }
                if (!end) continue;
                const int first = end <= LIMITS[0] ? 0 : end <= LIMITS[1] ? 1 : 2;      // the first map that this orbit belongs to
                for (int m = first; m < 3; ++m) ++mine[m];
                for (int n = 0; n < end; ++n) {
                    const int row = (int)std::floor((path[2 * n] + 2) * 128), col = (int)std::floor((path[2 * n + 1] + 1.5625) * 128);
                    if (row >= 0 && row < SIZE && col >= 0 && col < SIZE)
                        for (int m = first; m < 3; ++m) ++own[(size_t)((m * SIZE + row) * SIZE + col)];
                }
            }
        }
#pragma omp critical
        {
            for (size_t i = 0; i < maps.size(); ++i) maps[i] += own[i];
            for (int m = 0; m < 3; ++m) starts[m] += mine[m];
        }
    }
    std::ofstream("maps.bin", std::ios::binary).write(reinterpret_cast<const char*>(maps.data()), (std::streamsize)(maps.size() * 4));
    std::ofstream out("results.json");
    long long visits[3];
    uint32_t largest[3];
    for (int m = 0; m < 3; ++m) {
        const auto from = maps.begin() + m * SIZE * SIZE, to = from + SIZE * SIZE;
        visits[m] = 0;
        std::for_each(from, to, [&](uint32_t v) { visits[m] += v; });
        largest[m] = *std::max_element(from, to);
    }
    out << "{\"starts\": [" << starts[0] << ", " << starts[1] << ", " << starts[2] << "], \"visits\": [" << visits[0] << ", " << visits[1] << ", " << visits[2]
        << "], \"largest\": [" << largest[0] << ", " << largest[1] << ", " << largest[2] << "]}\n";
}
