#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>

int main() {
    const int COLS = 20480;
    const int ROWS = 20481;
    const int HALF = 10240;
    const std::size_t N = static_cast<std::size_t>(COLS) * static_cast<std::size_t>(ROWS);

    std::vector<unsigned char> land(N);
    std::vector<int> row_land(HALF + 1);
    std::vector<long long> row_water(HALF + 1);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i <= HALF; ++i) {
        const double y = static_cast<double>(HALF - i) / 8192.0;
        const std::size_t base = static_cast<std::size_t>(i) * static_cast<std::size_t>(COLS);
        int land_cnt = 0;
        long long water_sum = 0;
        for (int j = 0; j < COLS; ++j) {
            const double x = -2.0 + static_cast<double>(j) / 8192.0;
            bool is_land = false;
            long long cnt = 0;
            // Prune only points well inside the main cardioid or the
            // period-2 bulb; points near the boundary use full iteration.
            if (x >= -1.25 && x <= -0.75) {
                const double dx = x + 1.0;
                if (dx * dx + y * y < 0.0625 - 1e-9) {
                    is_land = true;
                }
            }
            if (!is_land && x <= 0.25) {
                const double dx = x - 0.25;
                const double p = std::sqrt(dx * dx + y * y);
                if (x + 2.0 * p * p - p - 0.25 < -1e-9) {
                    is_land = true;
                }
            }
            if (!is_land) {
                double re = 0.0;
                double im = 0.0;
                for (int step = 1; step <= 1000; ++step) {
                    const double new_re = re * re - im * im + x;
                    const double new_im = 2.0 * re * im + y;
                    re = new_re;
                    im = new_im;
                    if (re * re + im * im > 4.0) {
                        cnt = step;
                        break;
                    }
                }
                if (cnt == 0) {
                    is_land = true;
                } else {
                    water_sum += cnt;
                }
            }
            land[base + static_cast<std::size_t>(j)] = is_land ? 1 : 0;
            if (is_land) {
                ++land_cnt;
            }
        }
        row_land[static_cast<std::size_t>(i)] = land_cnt;
        row_water[static_cast<std::size_t>(i)] = water_sum;
        if (i != HALF) {
            const std::size_t mirror_base =
                static_cast<std::size_t>(ROWS - 1 - i) * static_cast<std::size_t>(COLS);
            for (int j = 0; j < COLS; ++j) {
                land[mirror_base + static_cast<std::size_t>(j)] =
                    land[base + static_cast<std::size_t>(j)];
            }
        }
    }

    long long land_total = row_land[static_cast<std::size_t>(HALF)];
    long long total = row_water[static_cast<std::size_t>(HALF)];
    for (int i = 0; i < HALF; ++i) {
        land_total += 2LL * static_cast<long long>(row_land[static_cast<std::size_t>(i)]);
        total += 2LL * row_water[static_cast<std::size_t>(i)];
    }

    struct Island {
        int size;
        int left;
        int right;
        int top;
        int bottom;
    };
    std::vector<Island> islands;
    std::vector<int> stack;
    stack.reserve(1024);

    for (int i = 0; i < ROWS; ++i) {
        const std::size_t base = static_cast<std::size_t>(i) * static_cast<std::size_t>(COLS);
        for (int j = 0; j < COLS; ++j) {
            const std::size_t idx = base + static_cast<std::size_t>(j);
            if (!land[idx]) {
                continue;
            }
            // Flood fill this island; marking on push keeps each point once.
            stack.clear();
            stack.push_back(static_cast<int>(idx));
            land[idx] = 0;
            int size = 0;
            int left = j;
            int right = j;
            int top = i;
            int bottom = i;
            while (!stack.empty()) {
                const int cur = stack.back();
                stack.pop_back();
                const int r = cur / COLS;
                const int c = cur - r * COLS;
                ++size;
                if (c < left) left = c;
                if (c > right) right = c;
                if (r < top) top = r;
                if (r > bottom) bottom = r;
                if (r > 0) {
                    const std::size_t n = static_cast<std::size_t>(cur - COLS);
                    if (land[n]) {
                        land[n] = 0;
                        stack.push_back(static_cast<int>(n));
                    }
                }
                if (r + 1 < ROWS) {
                    const std::size_t n = static_cast<std::size_t>(cur + COLS);
                    if (land[n]) {
                        land[n] = 0;
                        stack.push_back(static_cast<int>(n));
                    }
                }
                if (c > 0) {
                    const std::size_t n = static_cast<std::size_t>(cur - 1);
                    if (land[n]) {
                        land[n] = 0;
                        stack.push_back(static_cast<int>(n));
                    }
                }
                if (c + 1 < COLS) {
                    const std::size_t n = static_cast<std::size_t>(cur + 1);
                    if (land[n]) {
                        land[n] = 0;
                        stack.push_back(static_cast<int>(n));
                    }
                }
            }
            islands.push_back(Island{size, left, right, top, bottom});
        }
    }

    long long single = 0;
    for (const Island& isl : islands) {
        if (isl.size == 1) {
            ++single;
        }
    }

    std::sort(islands.begin(), islands.end(), [](const Island& a, const Island& b) {
        if (a.size != b.size) return a.size > b.size;
        if (a.top != b.top) return a.top < b.top;
        return a.left < b.left;
    });

    {
        std::ofstream out("islands.csv");
        out << "size,left,right,top,bottom\n";
        const std::size_t lim = std::min<std::size_t>(islands.size(), 200);
        for (std::size_t k = 0; k < lim; ++k) {
            out << islands[k].size << ',' << islands[k].left << ','
                << islands[k].right << ',' << islands[k].top << ','
                << islands[k].bottom << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"land\": " << land_total << ", \"islands\": "
            << islands.size() << ", \"single\": " << single
            << ", \"total\": " << total << "}\n";
    }
    return 0;
}
