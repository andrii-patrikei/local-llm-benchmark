#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>
#include <algorithm>

static const int COLS = 20480;
static const int ROWS = 20481;
static const int WORDS_PER_ROW = COLS / 64; // 320
static const int HALF_ROW = 10240;

static inline int find_root(std::vector<int> &parent, int v) {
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

static inline void unite(std::vector<int> &parent, int a, int b) {
    int ra = find_root(parent, a);
    int rb = find_root(parent, b);
    if (ra == rb) {
        return;
    }
    // Union by index order (deterministic); size not needed for correctness.
    if (ra < rb) {
        parent[rb] = ra;
    } else {
        parent[ra] = rb;
    }
}

struct Run {
    int start;
    int end;
    int row;
};

struct Component {
    int size;
    int left;
    int right;
    int top;
    int bottom;
};

int main() {
    std::vector<std::uint64_t> bits(static_cast<std::size_t>(ROWS) * WORDS_PER_ROW, 0ULL);

    long long land_nonaxis = 0;
    long long water_nonaxis = 0;
    long long land_axis = 0;
    long long water_axis = 0;

#pragma omp parallel for reduction(+:land_nonaxis, water_nonaxis, land_axis, water_axis) schedule(static)
    for (int i = 0; i <= HALF_ROW; ++i) {
        const double y = (10240.0 - static_cast<double>(i)) / 8192.0;
        const long double y_ld = (10240.0L - static_cast<long double>(i)) / 8192.0L;
        std::uint64_t *row_ptr = &bits[static_cast<std::size_t>(i) * WORDS_PER_ROW];
        long long local_land = 0;
        long long local_water = 0;
        for (int j = 0; j < COLS; ++j) {
            const double x = -2.0 + static_cast<double>(j) / 8192.0;
            const long double x_ld = -2.0L + static_cast<long double>(j) / 8192.0L;
            bool land = false;
            // Safe interior shortcuts: require a clear margin in long double,
            // otherwise fall back to the exact double iteration.
            const long double p = x_ld - 0.25L;
            const long double q = p * p + y_ld * y_ld;
            const long double cardioid_diff = (y_ld * y_ld) * 0.25L - q * (q + p);
            if (cardioid_diff > 1e-12L) {
                land = true;
            } else {
                const long double dx = x_ld + 1.0L;
                const long double bulb_diff = 0.0625L - (dx * dx + y_ld * y_ld);
                if (bulb_diff > 1e-12L) {
                    land = true;
                }
            }
            if (!land) {
                double re = 0.0;
                double im = 0.0;
                int escape = 0;
                for (int step = 1; step <= 1000; ++step) {
                    const double new_re = re * re - im * im + x;
                    const double new_im = 2.0 * re * im + y;
                    if (new_re * new_re + new_im * new_im > 4.0) {
                        escape = step;
                        break;
                    }
                    re = new_re;
                    im = new_im;
                }
                if (escape == 0) {
                    land = true;
                } else {
                    local_water += escape;
                }
            }
            if (land) {
                ++local_land;
                row_ptr[j >> 6] |= (1ULL << (j & 63));
            }
        }
        if (i == HALF_ROW) {
            land_axis += local_land;
            water_axis += local_water;
        } else {
            land_nonaxis += local_land;
            water_nonaxis += local_water;
        }
    }

    // Mirror rows below the real axis (conjugate symmetry, same escape counts).
    for (int i = 0; i < HALF_ROW; ++i) {
        const std::uint64_t *src = &bits[static_cast<std::size_t>(i) * WORDS_PER_ROW];
        std::uint64_t *dst = &bits[static_cast<std::size_t>(ROWS - 1 - i) * WORDS_PER_ROW];
        for (int w = 0; w < WORDS_PER_ROW; ++w) {
            dst[w] = src[w];
        }
    }

    const long long land_total = 2LL * land_nonaxis + land_axis;
    const long long total_water = 2LL * water_nonaxis + water_axis;

    // Extract land runs row by row.
    std::vector<Run> runs;
    runs.reserve(2000000);
    for (int i = 0; i < ROWS; ++i) {
        const std::uint64_t *row_ptr = &bits[static_cast<std::size_t>(i) * WORDS_PER_ROW];
        int run_start = -1;
        for (int w = 0; w < WORDS_PER_ROW; ++w) {
            const std::uint64_t word = row_ptr[w];
            for (int k = 0; k < 64; ++k) {
                const bool land = ((word >> k) & 1ULL) != 0ULL;
                const int col = w * 64 + k;
                if (land) {
                    if (run_start == -1) run_start = col;
                } else if (run_start != -1) {
                    runs.push_back(Run{run_start, col - 1, i});
                    run_start = -1;
                }
            }
        }
        if (run_start != -1) {
            runs.push_back(Run{run_start, COLS - 1, i});
        }
    }

    const int n_runs = static_cast<int>(runs.size());
    std::vector<int> parent(static_cast<std::size_t>(n_runs));
    for (int k = 0; k < n_runs; ++k) {
        parent[static_cast<std::size_t>(k)] = k;
    }

    // Union runs in adjacent rows that overlap in columns.
    std::size_t prev_begin = 0;
    std::size_t prev_end = 0; // exclusive
    int prev_row = -1;
    std::size_t cur_begin = 0;
    while (cur_begin < runs.size()) {
        std::size_t cur_end = cur_begin;
        while (cur_end < runs.size() && runs[cur_end].row == runs[cur_begin].row) {
            ++cur_end;
        }
        // Only union with the immediately preceding row; rows with no
        // land runs must break the chain.
        if (runs[cur_begin].row != prev_row + 1) {
            prev_begin = cur_begin;
            prev_end = cur_end;
            prev_row = runs[cur_begin].row;
            cur_begin = cur_end;
            continue;
        }
        std::size_t p = prev_begin;
        for (std::size_t c = cur_begin; c < cur_end; ++c) {
            while (p < prev_end && runs[p].end < runs[c].start) {
                ++p;
            }
            std::size_t q = p;
            while (q < prev_end && runs[q].start <= runs[c].end) {
                unite(parent, static_cast<int>(q), static_cast<int>(c));
                ++q;
            }
        }
        prev_begin = cur_begin;
        prev_end = cur_end;
        prev_row = runs[cur_begin].row;
        cur_begin = cur_end;
    }

    std::vector<int> agg_size(static_cast<std::size_t>(n_runs), 0);
    std::vector<int> agg_left(static_cast<std::size_t>(n_runs), std::numeric_limits<int>::max());
    std::vector<int> agg_right(static_cast<std::size_t>(n_runs), std::numeric_limits<int>::min());
    std::vector<int> agg_top(static_cast<std::size_t>(n_runs), std::numeric_limits<int>::max());
    std::vector<int> agg_bottom(static_cast<std::size_t>(n_runs), std::numeric_limits<int>::min());
    for (int k = 0; k < n_runs; ++k) {
        const int root = find_root(parent, k);
        const Run &r = runs[static_cast<std::size_t>(k)];
        agg_size[static_cast<std::size_t>(root)] += r.end - r.start + 1;
        if (r.start < agg_left[static_cast<std::size_t>(root)]) {
            agg_left[static_cast<std::size_t>(root)] = r.start;
        }
        if (r.end > agg_right[static_cast<std::size_t>(root)]) {
            agg_right[static_cast<std::size_t>(root)] = r.end;
        }
        if (r.row < agg_top[static_cast<std::size_t>(root)]) {
            agg_top[static_cast<std::size_t>(root)] = r.row;
        }
        if (r.row > agg_bottom[static_cast<std::size_t>(root)]) {
            agg_bottom[static_cast<std::size_t>(root)] = r.row;
        }
    }

    std::vector<Component> components;
    long long island_count = 0;
    long long single_count = 0;
    for (int k = 0; k < n_runs; ++k) {
        if (agg_size[static_cast<std::size_t>(k)] == 0) {
            continue;
        }
        ++island_count;
        if (agg_size[static_cast<std::size_t>(k)] == 1) {
            ++single_count;
        }
        components.push_back(Component{agg_size[static_cast<std::size_t>(k)],
                                      agg_left[static_cast<std::size_t>(k)],
                                      agg_right[static_cast<std::size_t>(k)],
                                      agg_top[static_cast<std::size_t>(k)],
                                      agg_bottom[static_cast<std::size_t>(k)]});
    }

    std::sort(components.begin(), components.end(), [](const Component &a, const Component &b) {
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
        const std::size_t take = components.size() < static_cast<std::size_t>(200) ? components.size() : static_cast<std::size_t>(200);
        for (std::size_t k = 0; k < take; ++k) {
            out << components[k].size << ',' << components[k].left << ',' << components[k].right << ','
                << components[k].top << ',' << components[k].bottom << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"land\": " << land_total << ", \"islands\": " << island_count
            << ", \"single\": " << single_count << ", \"total\": " << total_water << "}\n";
    }
    return 0;
}
