#include <cstdint>
#include <cmath>
#include <cstdio>
#include <vector>
#include <omp.h>

int main() {
    const int ROWS = 400;
    const int COLS = 400;
    const int CELLS = ROWS * COLS;
    const int TOTAL_POINTS = 4194304;
    const int MAX_N = 5000;

    std::vector<std::uint32_t> globalMaps(3 * static_cast<std::size_t>(CELLS), 0);
    std::uint64_t globalStarts[3] = {0, 0, 0};

    #pragma omp parallel
    {
        std::vector<std::uint32_t> localMaps(3 * static_cast<std::size_t>(CELLS), 0);
        std::uint64_t localStarts[3] = {0, 0, 0};
        std::vector<double> orbitRe(MAX_N);
        std::vector<double> orbitIm(MAX_N);

        #pragma omp for schedule(static)
        for (int idx = 0; idx < TOTAL_POINTS; ++idx) {
            int j = idx / 2048;
            int k = (idx % 2048) - 1024;
            double x = -2.0 + (j + 0.5) / 512.0;
            double y = (k + 0.5) / 512.0;

            double re = 0.0;
            double im = 0.0;
            int N = 0;
            for (int n = 1; n <= MAX_N; ++n) {
                double new_re = re * re - im * im + x;
                double new_im = 2.0 * re * im + y;
                re = new_re;
                im = new_im;
                orbitRe[n - 1] = re;
                orbitIm[n - 1] = im;
                if (re * re + im * im > 4.0) {
                    N = n;
                    break;
                }
            }
            if (N == 0) {
                continue;
            }
            if (N <= 50) {
                localStarts[0] += 1;
                localStarts[1] += 1;
                localStarts[2] += 1;
            } else if (N <= 500) {
                localStarts[1] += 1;
                localStarts[2] += 1;
            } else {
                localStarts[2] += 1;
            }

            int firstMap = (N <= 50) ? 0 : ((N <= 500) ? 1 : 2);
            for (int i = 0; i < N; ++i) {
                int row = static_cast<int>(std::floor((orbitRe[i] + 2.0) * 128.0));
                if (row < 0 || row >= ROWS) {
                    continue;
                }
                int col = static_cast<int>(std::floor((orbitIm[i] + 1.5625) * 128.0));
                if (col < 0 || col >= COLS) {
                    continue;
                }
                int cell = row * COLS + col;
                for (int m = firstMap; m < 3; ++m) {
                    localMaps[static_cast<std::size_t>(m) * CELLS + cell] += 1;
                }
            }
        }

        #pragma omp critical
        {
            for (std::size_t i = 0; i < localMaps.size(); ++i) {
                globalMaps[i] += localMaps[i];
            }
            for (int m = 0; m < 3; ++m) {
                globalStarts[m] += localStarts[m];
            }
        }
    }

    std::uint64_t visits[3] = {0, 0, 0};
    std::uint32_t largest[3] = {0, 0, 0};
    for (int m = 0; m < 3; ++m) {
        std::uint64_t sum = 0;
        std::uint32_t maxv = 0;
        for (int i = 0; i < CELLS; ++i) {
            std::uint32_t v = globalMaps[static_cast<std::size_t>(m) * CELLS + i];
            sum += v;
            if (v > maxv) {
                maxv = v;
            }
        }
        visits[m] = sum;
        largest[m] = maxv;
    }

    std::FILE* f = std::fopen("maps.bin", "wb");
    if (f == nullptr) {
        return 1;
    }
    std::size_t written = std::fwrite(globalMaps.data(), sizeof(std::uint32_t), globalMaps.size(), f);
    std::fclose(f);
    if (written != globalMaps.size()) {
        return 1;
    }

    std::FILE* jf = std::fopen("results.json", "w");
    if (jf == nullptr) {
        return 1;
    }
    std::fprintf(jf, "{\"starts\": [%llu, %llu, %llu], \"visits\": [%llu, %llu, %llu], \"largest\": [%llu, %llu, %llu]}",
                 static_cast<unsigned long long>(globalStarts[0]),
                 static_cast<unsigned long long>(globalStarts[1]),
                 static_cast<unsigned long long>(globalStarts[2]),
                 static_cast<unsigned long long>(visits[0]),
                 static_cast<unsigned long long>(visits[1]),
                 static_cast<unsigned long long>(visits[2]),
                 static_cast<unsigned long long>(largest[0]),
                 static_cast<unsigned long long>(largest[1]),
                 static_cast<unsigned long long>(largest[2]));
    std::fclose(jf);
    return 0;
}
