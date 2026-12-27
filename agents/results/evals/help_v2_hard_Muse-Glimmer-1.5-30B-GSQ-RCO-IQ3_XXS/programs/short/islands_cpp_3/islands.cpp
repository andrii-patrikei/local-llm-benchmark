#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>

namespace {

constexpr int COLS = 20480;
constexpr int HALF_ROWS = 10241; // rows 0..10240 inclusive
constexpr int TOTAL_ROWS = 20481;
constexpr int MAX_ITER = 1000;
constexpr int CYCLE_START = 20;
constexpr int CYCLE_MAX = 32;

struct RunInfo {
    int left;
    int right;
    int id;
};

int find_root(std::vector<int>& parent, int v) {
    int root = v;
    while (parent[root] != root) {
        root = parent[root];
    }
    while (parent[v] != root) {
        int nxt = parent[v];
        parent[v] = root;
        v = nxt;
    }
    return root;
}

void unite(std::vector<int>& parent,
           std::vector<int>& run_left,
           std::vector<int>& run_right,
           std::vector<int>& run_top,
           std::vector<int>& run_bottom,
           std::vector<long long>& run_size,
           int a, int b) {
    int ra = find_root(parent, a);
    int rb = find_root(parent, b);
    if (ra == rb) return;
    // attach rb under ra (keep root arbitrary; aggregates computed later)
    parent[rb] = ra;
    // merge bbox/size stored at roots (run_* indexed by root id)
    run_left[ra] = std::min(run_left[ra], run_left[rb]);
    run_right[ra] = std::max(run_right[ra], run_right[rb]);
    run_top[ra] = std::min(run_top[ra], run_top[rb]);
    run_bottom[ra] = std::max(run_bottom[ra], run_bottom[rb]);
    run_size[ra] += run_size[rb];
}

bool get_bit(const std::vector<std::uint8_t>& bits, int idx) {
    return (bits[idx >> 3] >> (idx & 7)) & 1u;
}

} // namespace

int main() {
    const int half_points = HALF_ROWS * COLS;
    std::vector<std::uint8_t> land_bits((static_cast<std::size_t>(half_points) + 7) / 8, 0);

    long long water_sum_top = 0;
    long long land_count_top = 0;

    // Compute top half including real axis row.
    #pragma omp parallel
    {
        long long local_water = 0;
        long long local_land = 0;
        #pragma omp for schedule(static)
        for (int i = 0; i < HALF_ROWS; ++i) {
            const double y = (10240 - i) / 8192.0;
            const int row_base = i * COLS;
            for (int j = 0; j < COLS; ++j) {
                const double x = -2.0 + j / 8192.0;
                // Main cardioid (strict interior, with safety margin):
                // 16*(x^2+y^2)-1 < 2*sqrt((1-4x)^2 + 16*y^2) is equivalent to
                // an attracting fixed point, hence never escapes.
                if (x >= -0.75 && x <= 0.25 && y >= -0.75 && y <= 0.75) {
                    const double a = 1.0 - 4.0 * x;
                    const double r = std::sqrt(a * a + 16.0 * y * y);
                    if (16.0 * (x * x + y * y) - 1.0 < 2.0 * r - 1e-9) {
                        ++local_land;
                        const int idx = row_base + j;
                        land_bits[idx >> 3] |= static_cast<std::uint8_t>(1u << (idx & 7));
                        continue;
                    }
                }
                // Period-2 bulb: disk centred at -1, radius 1/4 (exact test).
                if (x >= -1.25 && x <= -0.75 && y >= -0.25 && y <= 0.25) {
                    const double dx = x + 1.0;
                    if (dx * dx + y * y < 0.0625) {
                        ++local_land;
                        const int idx = row_base + j;
                        land_bits[idx >> 3] |= static_cast<std::uint8_t>(1u << (idx & 7));
                        continue;
                    }
                }
                double re = 0.0;
                double im = 0.0;
                bool escaped = false;
                int escape_step = 0;
                bool in_cycle_mode = false;
                double hist_re[CYCLE_MAX];
                double hist_im[CYCLE_MAX];
                int hist_count = 0;
                int hist_next = 0;
                for (int step = 1; step <= MAX_ITER; ++step) {
                    const double new_re = re * re - im * im + x;
                    const double new_im = 2.0 * re * im + y;
                    re = new_re;
                    im = new_im;
                    if (re * re + im * im > 4.0) {
                        escaped = true;
                        escape_step = step;
                        break;
                    }
                    if (step >= CYCLE_START) {
                        if (!in_cycle_mode) {
                            in_cycle_mode = true;
                            hist_count = 0;
                        }
                        bool is_cycle = false;
                        for (int k = 0; k < hist_count; ++k) {
                            if (hist_re[k] == re && hist_im[k] == im) {
                                is_cycle = true;
                                break;
                            }
                        }
                        if (is_cycle) {
                            break; // land: deterministic orbit repeats forever
                        }
                        hist_re[hist_next] = re;
                        hist_im[hist_next] = im;
                        hist_next = (hist_next + 1) % CYCLE_MAX;
                        if (hist_count < CYCLE_MAX) ++hist_count;
                    }
                }
                if (escaped) {
                    local_water += escape_step;
                } else {
                    ++local_land;
                    const int idx = row_base + j;
                    land_bits[idx >> 3] |= static_cast<std::uint8_t>(1u << (idx & 7));
                }
            }
        }
        #pragma omp critical
        {
            water_sum_top += local_water;
            land_count_top += local_land;
        }
    }

    // Row 10240 is the real axis (self-mirrored).
    long long land_middle = 0;
    for (int j = 0; j < COLS; ++j) {
        if (get_bit(land_bits, 10240 * COLS + j)) ++land_middle;
    }
    long long land_count = 2 * (land_count_top - land_middle) + land_middle;
    // water_sum_top includes middle row once; total = 2*top_without_middle + middle
    // recompute middle water contribution is not stored separately; instead
    // water_sum_top counted once for all half rows. Need middle row water sum.
    // Compute it directly (single row, cheap relative).
    long long water_middle = 0;
    {
        const double y = 0.0;
        for (int j = 0; j < COLS; ++j) {
            const double x = -2.0 + j / 8192.0;
            double re = 0.0;
            double im = 0.0;
            for (int step = 1; step <= MAX_ITER; ++step) {
                const double new_re = re * re - im * im + x;
                const double new_im = 2.0 * re * im + y;
                re = new_re;
                im = new_im;
                if (re * re + im * im > 4.0) {
                    water_middle += step;
                    break;
                }
            }
        }
    }
    long long total_water = 2 * (water_sum_top - water_middle) + water_middle;

    // Connected components via row runs and union-find.
    std::vector<int> parent;
    std::vector<int> run_left;
    std::vector<int> run_right;
    std::vector<int> run_top;
    std::vector<int> run_bottom;
    std::vector<long long> run_size;
    parent.reserve(1000000);
    run_left.reserve(1000000);
    run_right.reserve(1000000);
    run_top.reserve(1000000);
    run_bottom.reserve(1000000);
    run_size.reserve(1000000);

    std::vector<RunInfo> prev_runs;
    std::vector<RunInfo> cur_runs;

    for (int i = 0; i < TOTAL_ROWS; ++i) {
        const int src_row = (i <= 10240) ? i : (20480 - i);
        const int base = src_row * COLS;
        cur_runs.clear();
        int j = 0;
        while (j < COLS) {
            if (!get_bit(land_bits, base + j)) {
                ++j;
                continue;
            }
            const int start = j;
            while (j < COLS && get_bit(land_bits, base + j)) ++j;
            const int end = j - 1;
            const int id = static_cast<int>(parent.size());
            parent.push_back(id);
            run_left.push_back(start);
            run_right.push_back(end);
            run_top.push_back(i);
            run_bottom.push_back(i);
            run_size.push_back(static_cast<long long>(end - start + 1));
            cur_runs.push_back(RunInfo{start, end, id});
        }
        // union overlapping runs with previous row
        std::size_t p = 0;
        std::size_t q = 0;
        while (p < prev_runs.size() && q < cur_runs.size()) {
            if (prev_runs[p].right < cur_runs[q].left) {
                ++p;
            } else if (cur_runs[q].right < prev_runs[p].left) {
                ++q;
            } else {
                unite(parent, run_left, run_right, run_top, run_bottom, run_size,
                      prev_runs[p].id, cur_runs[q].id);
                if (prev_runs[p].right <= cur_runs[q].right) ++p;
                else ++q;
            }
        }
        prev_runs.swap(cur_runs);
    }

    struct Island {
        long long size;
        int left;
        int right;
        int top;
        int bottom;
    };
    std::vector<Island> islands;
    islands.reserve(parent.size());
    std::vector<char> seen(parent.size(), 0);
    for (std::size_t id = 0; id < parent.size(); ++id) {
        const int r = find_root(parent, static_cast<int>(id));
        if (!seen[r]) {
            seen[r] = 1;
            islands.push_back(Island{run_size[r], run_left[r], run_right[r], run_top[r], run_bottom[r]});
        }
    }
    long long single = 0;
    for (const auto& isl : islands) {
        if (isl.size == 1) ++single;
    }
    std::sort(islands.begin(), islands.end(), [](const Island& a, const Island& b) {
        if (a.size != b.size) return a.size > b.size;
        if (a.top != b.top) return a.top < b.top;
        return a.left < b.left;
    });

    {
        std::ofstream out("islands.csv");
        out << "size,left,right,top,bottom\n";
        const std::size_t take = std::min<std::size_t>(islands.size(), 200);
        for (std::size_t k = 0; k < take; ++k) {
            out << islands[k].size << ',' << islands[k].left << ',' << islands[k].right
                << ',' << islands[k].top << ',' << islands[k].bottom << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"land\": " << land_count << ", \"islands\": " << islands.size()
            << ", \"single\": " << single << ", \"total\": " << total_water << "}\n";
    }
    return 0;
}
