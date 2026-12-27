#include <algorithm>
#include <cstdint>
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>
#include <omp.h>

struct IslandStat {
    std::int64_t size;
    int left;
    int right;
    int top;
    int bottom;
};

int main() {
    const int COLS = 20480;
    const int ROWS = 20481;
    const int HALF = 10240; // row index of real axis

    const std::size_t total = static_cast<std::size_t>(ROWS) * static_cast<std::size_t>(COLS);
    const std::size_t words = (total + 63) / 64;
    std::vector<std::uint64_t> land(words, 0);

    auto set_land = [&](int row, int col) {
        std::size_t idx = static_cast<std::size_t>(row) * static_cast<std::size_t>(COLS) + static_cast<std::size_t>(col);
        land[idx >> 6] |= (std::uint64_t(1) << (idx & 63));
    };

    std::int64_t water_sum_half = 0; // counts for rows 0..10240

#pragma omp parallel reduction(+:water_sum_half)
    {
#pragma omp for schedule(static)
        for (int i = 0; i <= HALF; ++i) {
            double y = static_cast<double>(HALF - i) / 8192.0;
            int mirror_row = ROWS - 1 - i;
            for (int j = 0; j < COLS; ++j) {
                double x = -2.0 + static_cast<double>(j) / 8192.0;

                bool is_land = false;
                int escape_count = 0;

                // Period-2 bulb: closed disk centre -1 radius 1/4, safely shrunken.
                double dx = x + 1.0;
                if (dx * dx + y * y < 0.0625 - 1e-12) {
                    is_land = true;
                } else {
                    // Main cardioid: attracting fixed point z with |z| < 1/2,
                    // z = (1 - sqrt(1-4c))/2 (principal sqrt). Safely shrunken.
                    double a = 1.0 - 4.0 * x;
                    double b = -4.0 * y;
                    double r = std::sqrt(a * a + b * b);
                    // sqrt(a+bi): real >= 0
                    double sr = std::sqrt(0.5 * (r + a));
                    double si = (b >= 0.0) ? std::sqrt(0.5 * (r - a)) : -std::sqrt(0.5 * (r - a));
                    double zr = 0.5 * (1.0 - sr);
                    double zi = 0.5 * (-si);
                    if (zr * zr + zi * zi < 0.25 - 1e-9) {
                        is_land = true;
                    }
                }

                if (!is_land) {
                    double re = 0.0;
                    double im = 0.0;
                    bool escaped = false;
                    for (int step = 1; step <= 1000; ++step) {
                        double new_re = re * re - im * im + x;
                        double new_im = 2.0 * re * im + y;
                        re = new_re;
                        im = new_im;
                        if (re * re + im * im > 4.0) {
                            escape_count = step;
                            escaped = true;
                            break;
                        }
                    }
                    is_land = !escaped;
                }

                if (is_land) {
                    set_land(i, j);
                    if (mirror_row != i) set_land(mirror_row, j);
                } else {
                    water_sum_half += escape_count;
                }
            }
        }
    }

    // Mirror row HALF counted once; other rows counted twice.
    std::int64_t land_count = 0;
    // Count bits.
    for (std::uint64_t w : land) land_count += __builtin_popcountll(w);

    std::int64_t water_total = 2 * water_sum_half;
    // Subtract the middle row's water sum (it was doubled). Recompute middle row separately
    // would be expensive; instead compute it once here (single row, exact).
    {
        std::int64_t middle_water = 0;
        double y = 0.0;
        for (int j = 0; j < COLS; ++j) {
            double x = -2.0 + static_cast<double>(j) / 8192.0;
            bool is_land = false;
            int escape_count = 0;
            double dx = x + 1.0;
            if (dx * dx + y * y < 0.0625 - 1e-12) {
                is_land = true;
            } else {
                double a = 1.0 - 4.0 * x;
                double b = -4.0 * y;
                double r = std::sqrt(a * a + b * b);
                double sr = std::sqrt(0.5 * (r + a));
                double si = (b >= 0.0) ? std::sqrt(0.5 * (r - a)) : -std::sqrt(0.5 * (r - a));
                double zr = 0.5 * (1.0 - sr);
                double zi = 0.5 * (-si);
                if (zr * zr + zi * zi < 0.25 - 1e-9) is_land = true;
            }
            if (!is_land) {
                double re = 0.0, im = 0.0;
                bool escaped = false;
                for (int step = 1; step <= 1000; ++step) {
                    double new_re = re * re - im * im + x;
                    double new_im = 2.0 * re * im + y;
                    re = new_re; im = new_im;
                    if (re * re + im * im > 4.0) { escape_count = step; escaped = true; break; }
                }
                is_land = !escaped;
            }
            if (!is_land) middle_water += escape_count;
        }
        water_total -= middle_water; // 2*half includes middle twice, need once
    }

    // Island labelling by BFS, clearing land bits as visited.
    std::vector<IslandStat> islands;
    std::vector<int> queue;
    queue.reserve(100000);

    for (int i = 0; i < ROWS; ++i) {
        for (int j = 0; j < COLS; ++j) {
            std::size_t idx = static_cast<std::size_t>(i) * static_cast<std::size_t>(COLS) + static_cast<std::size_t>(j);
            if ((land[idx >> 6] & (std::uint64_t(1) << (idx & 63))) == 0) continue;
            // BFS from (i,j)
            queue.clear();
            queue.push_back(static_cast<int>(idx));
            // clear start bit
            land[idx >> 6] &= ~(std::uint64_t(1) << (idx & 63));
            std::size_t head = 0;
            std::int64_t size = 0;
            int left = j, right = j, top = i, bottom = i;
            while (head < queue.size()) {
                int cur = queue[head++];
                int r = cur / COLS;
                int c = cur - r * COLS;
                ++size;
                if (c < left) left = c;
                if (c > right) right = c;
                if (r < top) top = r;
                if (r > bottom) bottom = r;
                // neighbours
                // up
                if (r > 0) {
                    std::size_t nidx = static_cast<std::size_t>(cur - COLS);
                    if (land[nidx >> 6] & (std::uint64_t(1) << (nidx & 63))) {
                        land[nidx >> 6] &= ~(std::uint64_t(1) << (nidx & 63));
                        queue.push_back(static_cast<int>(nidx));
                    }
                }
                if (r + 1 < ROWS) {
                    std::size_t nidx = static_cast<std::size_t>(cur + COLS);
                    if (land[nidx >> 6] & (std::uint64_t(1) << (nidx & 63))) {
                        land[nidx >> 6] &= ~(std::uint64_t(1) << (nidx & 63));
                        queue.push_back(static_cast<int>(nidx));
                    }
                }
                if (c > 0) {
                    std::size_t nidx = static_cast<std::size_t>(cur - 1);
                    if (land[nidx >> 6] & (std::uint64_t(1) << (nidx & 63))) {
                        land[nidx >> 6] &= ~(std::uint64_t(1) << (nidx & 63));
                        queue.push_back(static_cast<int>(nidx));
                    }
                }
                if (c + 1 < COLS) {
                    std::size_t nidx = static_cast<std::size_t>(cur + 1);
                    if (land[nidx >> 6] & (std::uint64_t(1) << (nidx & 63))) {
                        land[nidx >> 6] &= ~(std::uint64_t(1) << (nidx & 63));
                        queue.push_back(static_cast<int>(nidx));
                    }
                }
            }
            islands.push_back(IslandStat{size, left, right, top, bottom});
        }
    }

    std::int64_t single = 0;
    for (const auto &st : islands) if (st.size == 1) ++single;

    std::sort(islands.begin(), islands.end(), [](const IslandStat &a, const IslandStat &b) {
        if (a.size != b.size) return a.size > b.size;
        if (a.top != b.top) return a.top < b.top;
        return a.left < b.left;
    });

    {
        std::ofstream out("islands.csv");
        out << "size,left,right,top,bottom\n";
        std::size_t n = islands.size() < 200 ? islands.size() : 200;
        for (std::size_t k = 0; k < n; ++k) {
            out << islands[k].size << ',' << islands[k].left << ',' << islands[k].right
                << ',' << islands[k].top << ',' << islands[k].bottom << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"land\": " << land_count << ", \"islands\": " << islands.size()
            << ", \"single\": " << single << ", \"total\": " << water_total << "}\n";
    }
    return 0;
}
