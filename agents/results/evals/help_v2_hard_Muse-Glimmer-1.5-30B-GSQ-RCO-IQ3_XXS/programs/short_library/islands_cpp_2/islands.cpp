#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

namespace {

constexpr int COLS = 20480;
constexpr int ROWS = 20481;
constexpr int MID = 10240;
constexpr int MAX_ITER = 1000;

// Returns 0 if land, otherwise the escape step (1..1000).
inline int classify(double x, double y) {
    // |c| > 2 escapes on step 1.
    if (x * x + y * y > 4.0) {
        return 1;
    }
    // Strict interior of the main cardioid: guaranteed land.
    {
        const double dx = x - 0.25;
        const double q = dx * dx + y * y;
        if (q * (q + dx) < 0.25 * y * y) {
            return 0;
        }
    }
    // Strict interior of the period-2 bulb: guaranteed land.
    {
        const double dx = x + 1.0;
        if (dx * dx + y * y < 1.0 / 16.0) {
            return 0;
        }
    }
    double re = 0.0;
    double im = 0.0;
    for (int step = 1; step <= MAX_ITER; ++step) {
        const double new_re = re * re - im * im + x;
        const double new_im = 2.0 * re * im + y;
        if (new_re * new_re + new_im * new_im > 4.0) {
            return step;
        }
        re = new_re;
        im = new_im;
    }
    return 0;
}

struct Run {
    std::int32_t row;
    std::int32_t left;
    std::int32_t right;
};

struct Agg {
    std::int64_t size = 0;
    std::int32_t left = 0;
    std::int32_t right = 0;
    std::int32_t top = 0;
    std::int32_t bottom = 0;
};

inline int find_root(std::vector<std::int32_t> &parent, std::int32_t v) {
    std::int32_t root = v;
    while (parent[root] != root) {
        root = parent[root];
    }
    while (parent[v] != v) {
        const std::int32_t nxt = parent[v];
        parent[v] = root;
        v = nxt;
    }
    return root;
}

inline void unite(std::vector<std::int32_t> &parent, std::int32_t a,
                  std::int32_t b) {
    a = find_root(parent, a);
    b = find_root(parent, b);
    if (a != b) {
        parent[b] = a;
    }
}

} // namespace

int main() {
    const std::size_t total_cells =
        static_cast<std::size_t>(ROWS) * static_cast<std::size_t>(COLS);
    std::vector<std::uint8_t> land(total_cells, 0);

    std::int64_t land_upper = 0;
    std::int64_t water_upper = 0;

    // Rows 0..MID (upper half including the real axis).
    #pragma omp parallel for reduction(+:land_upper, water_upper) schedule(static)
    for (int i = 0; i <= MID; ++i) {
        const double y = (MID - i) / 8192.0;
        std::uint8_t *row_ptr =
            &land[static_cast<std::size_t>(i) * static_cast<std::size_t>(COLS)];
        for (int j = 0; j < COLS; ++j) {
            const double x = -2.0 + j / 8192.0;
            const int res = classify(x, y);
            if (res == 0) {
                row_ptr[j] = 1;
                ++land_upper;
            } else {
                row_ptr[j] = 0;
                water_upper += res;
            }
        }
    }

    // Axis row counts, to undo the double counting when mirroring.
    std::int64_t land_axis = 0;
    std::int64_t water_axis = 0;
    {
        const double y = (MID - MID) / 8192.0;
        for (int j = 0; j < COLS; ++j) {
            const double x = -2.0 + j / 8192.0;
            const int res = classify(x, y);
            if (res == 0) {
                ++land_axis;
            } else {
                water_axis += res;
            }
        }
    }

    // Mirror the upper half into the lower half.
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < MID; ++i) {
        const int mirror = ROWS - 1 - i;
        std::memcpy(
            &land[static_cast<std::size_t>(mirror) *
                  static_cast<std::size_t>(COLS)],
            &land[static_cast<std::size_t>(i) * static_cast<std::size_t>(COLS)],
            static_cast<std::size_t>(COLS));
    }

    const std::int64_t total_land = 2 * land_upper - land_axis;
    const std::int64_t total_water = 2 * water_upper - water_axis;

    // Build land runs row by row, unioning runs of a row with runs of
    // the previous row that overlap in columns.
    std::vector<Run> runs;
    runs.reserve(8000000);
    std::vector<std::int32_t> parent;
    parent.reserve(8000000);

    std::vector<std::int32_t> prev_left;
    std::vector<std::int32_t> prev_right;
    std::vector<std::int32_t> prev_index;

    for (int i = 0; i < ROWS; ++i) {
        const std::uint8_t *row_ptr =
            &land[static_cast<std::size_t>(i) * static_cast<std::size_t>(COLS)];
        std::vector<std::int32_t> cur_left;
        std::vector<std::int32_t> cur_right;
        std::vector<std::int32_t> cur_index;
        for (int j = 0; j < COLS;) {
            if (row_ptr[j] == 0) {
                ++j;
                continue;
            }
            const int left = j;
            while (j < COLS && row_ptr[j] != 0) {
                ++j;
            }
            const int right = j - 1;
            const std::int32_t idx =
                static_cast<std::int32_t>(runs.size());
            runs.push_back(Run{static_cast<std::int32_t>(i),
                               static_cast<std::int32_t>(left),
                               static_cast<std::int32_t>(right)});
            parent.push_back(idx);
            cur_left.push_back(left);
            cur_right.push_back(right);
            cur_index.push_back(idx);
        }
        // Union each current run with overlapping previous runs.
        std::size_t p = 0;
        for (std::size_t k = 0; k < cur_left.size(); ++k) {
            while (p < prev_left.size() && prev_right[p] < cur_left[k]) {
                ++p;
            }
            for (std::size_t q = p; q < prev_left.size() &&
                                   prev_left[q] <= cur_right[k]; ++q) {
                unite(parent, cur_index[k], prev_index[q]);
            }
        }
        prev_left.swap(cur_left);
        prev_right.swap(cur_right);
        prev_index.swap(cur_index);
    }

    const std::size_t num_runs = runs.size();
    std::vector<Agg> agg(num_runs);
    for (std::size_t i = 0; i < num_runs; ++i) {
        const std::int32_t root = find_root(parent, static_cast<std::int32_t>(i));
        Agg &a = agg[static_cast<std::size_t>(root)];
        a.size += static_cast<std::int64_t>(runs[i].right - runs[i].left + 1);
        if (a.size == static_cast<std::int64_t>(runs[i].right - runs[i].left + 1)) {
            a.left = runs[i].left;
            a.right = runs[i].right;
            a.top = runs[i].row;
            a.bottom = runs[i].row;
        } else {
            if (runs[i].left < a.left) a.left = runs[i].left;
            if (runs[i].right > a.right) a.right = runs[i].right;
            if (runs[i].row < a.top) a.top = runs[i].row;
            if (runs[i].row > a.bottom) a.bottom = runs[i].row;
        }
    }

    std::vector<Agg> islands;
    islands.reserve(1024);
    std::int64_t single = 0;
    for (std::size_t i = 0; i < num_runs; ++i) {
        if (find_root(parent, static_cast<std::int32_t>(i)) ==
            static_cast<std::int32_t>(i)) {
            if (agg[i].size == 1) {
                ++single;
            }
            islands.push_back(agg[i]);
        }
    }
    const std::int64_t num_islands = static_cast<std::int64_t>(islands.size());

    std::sort(islands.begin(), islands.end(), [](const Agg &a, const Agg &b) {
        if (a.size != b.size) return a.size > b.size;
        if (a.top != b.top) return a.top < b.top;
        return a.left < b.left;
    });

    {
        std::ofstream out("islands.csv");
        out << "size,left,right,top,bottom\n";
        const std::size_t take =
            islands.size() < 200 ? islands.size() : 200;
        for (std::size_t i = 0; i < take; ++i) {
            out << islands[i].size << ',' << islands[i].left << ','
                << islands[i].right << ',' << islands[i].top << ','
                << islands[i].bottom << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"land\": " << total_land << ", \"islands\": "
            << num_islands << ", \"single\": " << single
            << ", \"total\": " << total_water << "}\n";
    }
    return 0;
}
