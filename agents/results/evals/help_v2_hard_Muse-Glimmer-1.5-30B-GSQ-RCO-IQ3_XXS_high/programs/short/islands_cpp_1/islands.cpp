#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
#include <algorithm>

int main() {
    const int COLS = 20480;
    const int HALF_ROWS = 10241; // rows 0..10240
    const int FULL_ROWS = 20481;
    const int ITER_MAX = 1000;

    std::vector<double> xs(COLS);
    for (int j = 0; j < COLS; ++j) {
        xs[j] = -2.0 + static_cast<double>(j) / 8192.0;
    }
    std::vector<double> ys(HALF_ROWS);
    for (int i = 0; i < HALF_ROWS; ++i) {
        ys[i] = static_cast<double>(10240 - i) / 8192.0;
    }

    const std::size_t total_cells = static_cast<std::size_t>(HALF_ROWS) * static_cast<std::size_t>(COLS);
    std::vector<std::uint8_t> land(total_cells, 0); // 1 = unvisited land, 2 = visited land

    long long land_top = 0;
    long long total_top = 0; // sum of water counts in half

    // Rows 0..10239 in parallel; middle row separately to get its totals.
    long long land_middle = 0;
    long long total_middle = 0;
    {
        long long sum_land = 0;
        long long sum_total = 0;
        #pragma omp parallel for reduction(+:sum_land, sum_total) schedule(dynamic, 8)
        for (int i = 0; i < HALF_ROWS - 1; ++i) {
            const double y = ys[i];
            const double y2 = y * y;
            std::uint8_t* row_ptr = &land[static_cast<std::size_t>(i) * static_cast<std::size_t>(COLS)];
            for (int j = 0; j < COLS; ++j) {
                const double x = xs[j];
                if (x * x + y2 > 4.0) {
                    sum_total += 1;
                    continue;
                }
                const double dx = x - 0.25;
                const double q = dx * dx + y2;
                if (q * (q + dx) < y2 * 0.25) {
                    row_ptr[j] = 1;
                    ++sum_land;
                    continue;
                }
                const double dpx = x + 1.0;
                if (dpx * dpx + y2 < 0.0625) {
                    row_ptr[j] = 1;
                    ++sum_land;
                    continue;
                }
                double re = 0.0;
                double im = 0.0;
                bool escaped = false;
                int count = 0;
                for (int step = 1; step <= ITER_MAX; ++step) {
                    const double new_re = re * re - im * im + x;
                    const double new_im = 2.0 * re * im + y;
                    if (new_re * new_re + new_im * new_im > 4.0) {
                        escaped = true;
                        count = step;
                        break;
                    }
                    if (new_re == re && new_im == im) {
                        break;
                    }
                    re = new_re;
                    im = new_im;
                }
                if (escaped) {
                    sum_total += count;
                } else {
                    row_ptr[j] = 1;
                    ++sum_land;
                }
            }
        }
        land_top = sum_land;
        total_top = sum_total;
    }
    // Middle row serially.
    {
        const int i = HALF_ROWS - 1;
        const double y = ys[i];
        const double y2 = y * y;
        std::uint8_t* row_ptr = &land[static_cast<std::size_t>(i) * static_cast<std::size_t>(COLS)];
        for (int j = 0; j < COLS; ++j) {
            const double x = xs[j];
            if (x * x + y2 > 4.0) {
                total_middle += 1;
                continue;
            }
            const double dx = x - 0.25;
            const double q = dx * dx + y2;
            if (q * (q + dx) < y2 * 0.25) {
                row_ptr[j] = 1;
                ++land_middle;
                continue;
            }
            const double dpx = x + 1.0;
            if (dpx * dpx + y2 < 0.0625) {
                row_ptr[j] = 1;
                ++land_middle;
                continue;
            }
            double re = 0.0;
            double im = 0.0;
            bool escaped = false;
            int count = 0;
            for (int step = 1; step <= ITER_MAX; ++step) {
                const double new_re = re * re - im * im + x;
                const double new_im = 2.0 * re * im + y;
                if (new_re * new_re + new_im * new_im > 4.0) {
                    escaped = true;
                    count = step;
                    break;
                }
                if (new_re == re && new_im == im) {
                    break;
                }
                re = new_re;
                im = new_im;
            }
            if (escaped) {
                total_middle += count;
            } else {
                row_ptr[j] = 1;
                ++land_middle;
            }
        }
    }
    land_top += land_middle;
    total_top += total_middle;

    // Flood fill components in the half grid.
    struct Comp {
        long long size;
        int left;
        int right;
        int top;
        int bottom;
        long long middle_cnt;
    };
    std::vector<Comp> comps;
    std::vector<int> stack;
    stack.reserve(1024);

    for (int i = 0; i < HALF_ROWS; ++i) {
        const std::size_t row_base = static_cast<std::size_t>(i) * static_cast<std::size_t>(COLS);
        for (int j = 0; j < COLS; ++j) {
            if (land[row_base + static_cast<std::size_t>(j)] != 1) {
                continue;
            }
            // Start a new component.
            Comp c;
            c.size = 0;
            c.left = j;
            c.right = j;
            c.top = i;
            c.bottom = i;
            c.middle_cnt = 0;
            stack.clear();
            const int start_idx = static_cast<int>(row_base + static_cast<std::size_t>(j));
            land[static_cast<std::size_t>(start_idx)] = 2;
            stack.push_back(start_idx);
            while (!stack.empty()) {
                const int idx = stack.back();
                stack.pop_back();
                const int r = idx / COLS;
                const int col = idx % COLS;
                ++c.size;
                if (col < c.left) c.left = col;
                if (col > c.right) c.right = col;
                if (r < c.top) c.top = r;
                if (r > c.bottom) c.bottom = r;
                if (r == HALF_ROWS - 1) ++c.middle_cnt;
                // Neighbours: up, down, left, right.
                if (r > 0) {
                    const std::size_t nidx = static_cast<std::size_t>(idx - COLS);
                    if (land[nidx] == 1) {
                        land[nidx] = 2;
                        stack.push_back(static_cast<int>(nidx));
                    }
                }
                if (r + 1 < HALF_ROWS) {
                    const std::size_t nidx = static_cast<std::size_t>(idx + COLS);
                    if (land[nidx] == 1) {
                        land[nidx] = 2;
                        stack.push_back(static_cast<int>(nidx));
                    }
                }
                if (col > 0) {
                    const std::size_t nidx = static_cast<std::size_t>(idx - 1);
                    if (land[nidx] == 1) {
                        land[nidx] = 2;
                        stack.push_back(static_cast<int>(nidx));
                    }
                }
                if (col + 1 < COLS) {
                    const std::size_t nidx = static_cast<std::size_t>(idx + 1);
                    if (land[nidx] == 1) {
                        land[nidx] = 2;
                        stack.push_back(static_cast<int>(nidx));
                    }
                }
            }
            comps.push_back(c);
        }
    }

    struct FullIsland {
        long long size;
        int left;
        int right;
        int top;
        int bottom;
    };
    std::vector<FullIsland> full;
    full.reserve(comps.size() * 2);
    long long islands_full = 0;
    long long single_full = 0;

    for (const Comp& c : comps) {
        const bool touches = (c.bottom == HALF_ROWS - 1);
        if (touches) {
            ++islands_full;
            const long long full_size = 2 * c.size - c.middle_cnt;
            if (full_size == 1) ++single_full;
            FullIsland fi;
            fi.size = full_size;
            fi.left = c.left;
            fi.right = c.right;
            fi.top = c.top;
            fi.bottom = FULL_ROWS - 1 - c.top; // 20480 - top
            full.push_back(fi);
        } else {
            islands_full += 2;
            if (c.size == 1) single_full += 2;
            FullIsland a;
            a.size = c.size;
            a.left = c.left;
            a.right = c.right;
            a.top = c.top;
            a.bottom = c.bottom;
            full.push_back(a);
            FullIsland b;
            b.size = c.size;
            b.left = c.left;
            b.right = c.right;
            b.top = FULL_ROWS - 1 - c.bottom; // 20480 - bottom
            b.bottom = FULL_ROWS - 1 - c.top; // 20480 - top
            full.push_back(b);
        }
    }

    const long long land_full = 2 * land_top - land_middle;
    const long long total_full = 2 * total_top - total_middle;

    std::sort(full.begin(), full.end(), [](const FullIsland& a, const FullIsland& b) {
        if (a.size != b.size) return a.size > b.size;
        if (a.top != b.top) return a.top < b.top;
        return a.left < b.left;
    });

    {
        std::ofstream out("islands.csv");
        out << "size,left,right,top,bottom\n";
        const std::size_t n = full.size() < 200 ? full.size() : 200;
        for (std::size_t k = 0; k < n; ++k) {
            out << full[k].size << ',' << full[k].left << ',' << full[k].right
                << ',' << full[k].top << ',' << full[k].bottom << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"land\": " << land_full << ", \"islands\": " << islands_full
            << ", \"single\": " << single_full << ", \"total\": " << total_full << "}\n";
    }
    return 0;
}
