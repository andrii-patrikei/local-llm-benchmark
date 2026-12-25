#include <cstdint>
#include <cmath>
#include <fstream>
#include <vector>
#include <omp.h>

int main() {
    const int NX = 2048;
    const int NY = 2048;
    const int TOTAL = NX * NY;
    const int MAXN = 5000;
    const int THRESH[3] = {50, 500, 5000};
    const int MAPSIZE = 400;

    // First pass: compute escape time N for each starting point.
    // N == 0 means no escape within 1..5000.
    std::vector<std::uint16_t> escape_time(static_cast<std::size_t>(TOTAL), 0);

#pragma omp parallel for schedule(static)
    for (int idx = 0; idx < TOTAL; ++idx) {
        int j = idx % NX;
        int k = idx / NX - 1024;
        double x = -2.0 + (static_cast<double>(j) + 0.5) / 512.0;
        double y = (static_cast<double>(k) + 0.5) / 512.0;
        double re = 0.0;
        double im = 0.0;
        std::uint16_t n_escape = 0;
        for (int n = 1; n <= MAXN; ++n) {
            double new_re = re * re - im * im + x;
            double new_im = 2.0 * re * im + y;
            re = new_re;
            im = new_im;
            if (new_re * new_re + new_im * new_im > 4.0) {
                n_escape = static_cast<std::uint16_t>(n);
                break;
            }
        }
        escape_time[static_cast<std::size_t>(idx)] = n_escape;
    }

    // Global maps (three of them).
    std::vector<std::uint32_t> maps(3 * MAPSIZE * MAPSIZE, 0);

#pragma omp parallel
    {
        // Thread-local maps.
        std::vector<std::uint32_t> local_maps(3 * MAPSIZE * MAPSIZE, 0);

#pragma omp for schedule(static)
        for (int idx = 0; idx < TOTAL; ++idx) {
            std::uint16_t n_escape = escape_time[static_cast<std::size_t>(idx)];
            if (n_escape == 0) {
                continue;
            }
            int j = idx % NX;
            int k = idx / NX - 1024;
            double x = -2.0 + (static_cast<double>(j) + 0.5) / 512.0;
            double y = (static_cast<double>(k) + 0.5) / 512.0;
            double re = 0.0;
            double im = 0.0;
            for (int n = 1; n <= n_escape; ++n) {
                double new_re = re * re - im * im + x;
                double new_im = 2.0 * re * im + y;
                re = new_re;
                im = new_im;
                int row = static_cast<int>(std::floor((re + 2.0) * 128.0));
                int col = static_cast<int>(std::floor((im + 1.5625) * 128.0));
                if (row >= 0 && row < MAPSIZE && col >= 0 && col < MAPSIZE) {
                    std::size_t cell = static_cast<std::size_t>(row) * MAPSIZE + static_cast<std::size_t>(col);
                    if (n_escape <= 50) {
                        ++local_maps[cell];
                        ++local_maps[MAPSIZE * MAPSIZE + cell];
                        ++local_maps[2 * MAPSIZE * MAPSIZE + cell];
                    } else if (n_escape <= 500) {
                        ++local_maps[MAPSIZE * MAPSIZE + cell];
                        ++local_maps[2 * MAPSIZE * MAPSIZE + cell];
                    } else {
                        ++local_maps[2 * MAPSIZE * MAPSIZE + cell];
                    }
                }
            }
        }

#pragma omp critical
        {
            for (std::size_t i = 0; i < local_maps.size(); ++i) {
                maps[i] += local_maps[i];
            }
        }
    }

    // Statistics.
    long long starts[3] = {0, 0, 0};
    for (int idx = 0; idx < TOTAL; ++idx) {
        std::uint16_t n_escape = escape_time[static_cast<std::size_t>(idx)];
        if (n_escape != 0) {
            for (int m = 0; m < 3; ++m) {
                if (n_escape <= THRESH[m]) {
                    ++starts[m];
                }
            }
        }
    }
    long long visits[3] = {0, 0, 0};
    long long largest[3] = {0, 0, 0};
    for (int m = 0; m < 3; ++m) {
        std::size_t base = static_cast<std::size_t>(m) * MAPSIZE * MAPSIZE;
        for (std::size_t i = 0; i < static_cast<std::size_t>(MAPSIZE * MAPSIZE); ++i) {
            std::uint32_t v = maps[base + i];
            visits[m] += static_cast<long long>(v);
            if (static_cast<long long>(v) > largest[m]) {
                largest[m] = static_cast<long long>(v);
            }
        }
    }

    // Write maps.bin (little-endian uint32, native on x86).
    {
        std::ofstream out("maps.bin", std::ios::binary);
        for (std::size_t i = 0; i < maps.size(); ++i) {
            std::uint32_t v = maps[i];
            char bytes[4];
            bytes[0] = static_cast<char>(v & 0xFFu);
            bytes[1] = static_cast<char>((v >> 8) & 0xFFu);
            bytes[2] = static_cast<char>((v >> 16) & 0xFFu);
            bytes[3] = static_cast<char>((v >> 24) & 0xFFu);
            out.write(bytes, 4);
        }
    }

    // Write results.json.
    {
        std::ofstream out("results.json");
        out << "{\"starts\": [" << starts[0] << ", " << starts[1] << ", " << starts[2]
            << "], \"visits\": [" << visits[0] << ", " << visits[1] << ", " << visits[2]
            << "], \"largest\": [" << largest[0] << ", " << largest[1] << ", " << largest[2] << "]}";
    }
    return 0;
}
