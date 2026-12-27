#include <algorithm>
#include <cstdint>
#include <fstream>
#include <vector>
#include <omp.h>

constexpr int COLS = 20480;
constexpr int ROWS = 20481;
constexpr int HALF_ROWS = 10241;
constexpr int AXIS_ROW = 10240;
constexpr int WORDS_PER_ROW = 320;

struct RunInfo {
    int start;
    int end;
    int label;
};

struct Island {
    int size;
    int left;
    int right;
    int top;
    int bottom;
};

int find_root(std::vector<int> &parent, int v) {
    int root = v;
    while (parent[root] != root) {
        root = parent[root];
    }
    while (parent[v] != v) {
        int next = parent[v];
        parent[v] = root;
        v = next;
    }
    return root;
}

void union_sets(std::vector<int> &parent, std::vector<int> &comp_size, int a, int b) {
    int ra = find_root(parent, a);
    int rb = find_root(parent, b);
    if (ra == rb) {
        return;
    }
    if (comp_size[ra] < comp_size[rb]) {
        std::swap(ra, rb);
    }
    parent[rb] = ra;
    comp_size[ra] += comp_size[rb];
}

template <typename F>
void enumerate_runs(const std::uint64_t *row, F &&visit) {
    int cur_start = -1;
    for (int widx = 0; widx < WORDS_PER_ROW; ++widx) {
        std::uint64_t w = row[widx];
        int base = widx * 64;
        if (cur_start >= 0 && (w & std::uint64_t(1)) == 0) {
            visit(cur_start, base - 1);
            cur_start = -1;
        }
        int consumed = 0;
        while (w != 0) {
            int tz = __builtin_ctzll(w);
            int pos = base + consumed + tz;
            if (cur_start < 0) {
                cur_start = pos;
            }
            w >>= tz;
            consumed += tz;
            int ones;
            if (w == ~std::uint64_t(0)) {
                ones = 64 - consumed;
            } else {
                ones = __builtin_ctzll(~w);
            }
            if (ones < 64 - consumed) {
                visit(cur_start, pos + ones - 1);
                cur_start = -1;
                w >>= ones;
            } else {
                w = 0;
            }
            consumed += ones;
        }
    }
    if (cur_start >= 0) {
        visit(cur_start, COLS - 1);
    }
}

int main() {
    std::vector<double> xs(COLS);
    for (int j = 0; j < COLS; ++j) {
        xs[j] = -2.0 + static_cast<double>(j) / 8192.0;
    }
    std::vector<double> ys(HALF_ROWS);
    for (int i = 0; i < HALF_ROWS; ++i) {
        ys[i] = (10240.0 - static_cast<double>(i)) / 8192.0;
    }

    std::vector<std::uint64_t> bits(static_cast<std::size_t>(HALF_ROWS) * WORDS_PER_ROW, 0);

    int max_threads = omp_get_max_threads();
    std::vector<unsigned long long> water_sums(static_cast<std::size_t>(max_threads), 0);
    std::vector<unsigned long long> axis_sums(static_cast<std::size_t>(max_threads), 0);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        unsigned long long water_local = 0;
        unsigned long long axis_local = 0;
        #pragma omp for schedule(static, 1)
        for (int i = 0; i < HALF_ROWS; ++i) {
            double y = ys[i];
            std::uint64_t *row = bits.data() + static_cast<std::size_t>(i) * WORDS_PER_ROW;
            unsigned long long row_water = 0;
            for (int j = 0; j < COLS; ++j) {
                double x = xs[j];
                double x2 = x * x + y * y;
                if (x2 > 4.0) {
                    row_water += 1;
                    continue;
                }
                double dx = x - 0.25;
                double q = dx * dx + y * y;
                if (q * (q + dx) < 0.25 * y * y - 1e-12) {
                    row[static_cast<std::size_t>(j) >> 6] |= std::uint64_t(1) << (j & 63);
                    continue;
                }
                double px = x + 1.0;
                if (px * px + y * y < 0.0625 - 1e-12) {
                    row[static_cast<std::size_t>(j) >> 6] |= std::uint64_t(1) << (j & 63);
                    continue;
                }
                double re = 0.0;
                double im = 0.0;
                bool escaped = false;
                int count = 0;
                for (int step = 1; step <= 1000; ++step) {
                    double new_re = re * re - im * im + x;
                    double new_im = 2.0 * re * im + y;
                    re = new_re;
                    im = new_im;
                    if (re * re + im * im > 4.0) {
                        escaped = true;
                        count = step;
                        break;
                    }
                }
                if (escaped) {
                    row_water += static_cast<unsigned long long>(count);
                } else {
                    row[static_cast<std::size_t>(j) >> 6] |= std::uint64_t(1) << (j & 63);
                }
            }
            water_local += row_water;
            if (i == AXIS_ROW) {
                axis_local = row_water;
            }
        }
        water_sums[static_cast<std::size_t>(tid)] = water_local;
        axis_sums[static_cast<std::size_t>(tid)] = axis_local;
    }

    unsigned long long upper_water = 0;
    unsigned long long axis_water = 0;
    for (unsigned long long v : water_sums) {
        upper_water += v;
    }
    for (unsigned long long v : axis_sums) {
        axis_water += v;
    }
    unsigned long long total_water = 2ULL * upper_water - axis_water;

    // First pass: runs and unions between neighbouring rows.
    std::vector<int> parent;
    std::vector<int> comp_size;
    std::vector<RunInfo> prev_runs;
    std::vector<RunInfo> cur_runs;
    int run_counter = 0;

    for (int i = 0; i < ROWS; ++i) {
        cur_runs.clear();
        int src = (i <= AXIS_ROW) ? i : (ROWS - 1 - i);
        const std::uint64_t *row = bits.data() + static_cast<std::size_t>(src) * WORDS_PER_ROW;
        int prev_idx = 0;
        enumerate_runs(row, [&](int start, int end) {
            int label = run_counter++;
            parent.push_back(label);
            comp_size.push_back(1);
            cur_runs.push_back(RunInfo{start, end, label});
            while (prev_idx < static_cast<int>(prev_runs.size()) && prev_runs[static_cast<std::size_t>(prev_idx)].end < start) {
                ++prev_idx;
            }
            for (int q = prev_idx; q < static_cast<int>(prev_runs.size()) && prev_runs[static_cast<std::size_t>(q)].start <= end; ++q) {
                union_sets(parent, comp_size, label, prev_runs[static_cast<std::size_t>(q)].label);
            }
        });
        prev_runs.swap(cur_runs);
    }

    int num_runs = run_counter;
    std::vector<int> agg_size(static_cast<std::size_t>(num_runs), 0);
    std::vector<int> agg_left(static_cast<std::size_t>(num_runs), COLS);
    std::vector<int> agg_right(static_cast<std::size_t>(num_runs), -1);
    std::vector<int> agg_top(static_cast<std::size_t>(num_runs), ROWS);
    std::vector<int> agg_bottom(static_cast<std::size_t>(num_runs), -1);

    run_counter = 0;
    for (int i = 0; i < ROWS; ++i) {
        int src = (i <= AXIS_ROW) ? i : (ROWS - 1 - i);
        const std::uint64_t *row = bits.data() + static_cast<std::size_t>(src) * WORDS_PER_ROW;
        enumerate_runs(row, [&](int start, int end) {
            int root = find_root(parent, run_counter++);
            std::size_t r = static_cast<std::size_t>(root);
            agg_size[r] += end - start + 1;
            if (start < agg_left[r]) {
                agg_left[r] = start;
            }
            if (end > agg_right[r]) {
                agg_right[r] = end;
            }
            if (i < agg_top[r]) {
                agg_top[r] = i;
            }
            if (i > agg_bottom[r]) {
                agg_bottom[r] = i;
            }
        });
    }

    std::vector<Island> islands;
    unsigned long long land = 0;
    unsigned long long single = 0;
    for (int r = 0; r < num_runs; ++r) {
        std::size_t idx = static_cast<std::size_t>(r);
        if (agg_size[idx] > 0) {
            land += static_cast<unsigned long long>(agg_size[idx]);
            if (agg_size[idx] == 1) {
                ++single;
            }
            islands.push_back(Island{agg_size[idx], agg_left[idx], agg_right[idx], agg_top[idx], agg_bottom[idx]});
        }
    }

    std::sort(islands.begin(), islands.end(), [](const Island &a, const Island &b) {
        if (a.size != b.size) {
            return a.size > b.size;
        }
        if (a.top != b.top) {
            return a.top < b.top;
        }
        if (a.left != b.left) {
            return a.left < b.left;
        }
        if (a.right != b.right) {
            return a.right < b.right;
        }
        return a.bottom < b.bottom;
    });

    {
        std::ofstream out("islands.csv");
        out << "size,left,right,top,bottom\n";
        std::size_t limit = islands.size() < 200 ? islands.size() : 200;
        for (std::size_t k = 0; k < limit; ++k) {
            out << islands[k].size << ',' << islands[k].left << ',' << islands[k].right << ','
                << islands[k].top << ',' << islands[k].bottom << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"land\": " << land << ", \"islands\": " << islands.size()
            << ", \"single\": " << single << ", \"total\": " << total_water << "}\n";
    }
    return 0;
}
