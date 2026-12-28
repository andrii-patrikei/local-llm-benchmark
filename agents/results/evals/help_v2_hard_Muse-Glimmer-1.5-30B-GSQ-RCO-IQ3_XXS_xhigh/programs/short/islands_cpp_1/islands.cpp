#include <cstdint>
#include <vector>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <cmath>

namespace {

constexpr int kCols = 20480;
constexpr int kRows = 20481;
constexpr int kHalfRows = 10241;  // rows 0..10240
constexpr int kAxisRow = 10240;
constexpr int kMaxIter = 1000;
constexpr double kStep = 1.0 / 8192.0;

// True iff c is strictly inside the main cardioid, with a safety margin
// far above double rounding error.  The attracting fixed point of
// z -> z*z + c satisfies z^2 - z + c = 0 and |2z| < 1 exactly when c
// is inside the main cardioid.  With d = 1 - 4c = dre + i*dim and
// sqrt(d) = a + i*b (a >= 0), the smaller root is (1 - a - i*b)/2,
// so interior iff (1-a)^2 + b^2 < 1.
inline bool in_main_cardioid(double x, double y) {
    const double dre = 1.0 - 4.0 * x;
    const double dim = -4.0 * y;
    const double md = std::sqrt(dre * dre + dim * dim);
    const double a = std::sqrt((md + dre) * 0.5);
    const double b2 = (md - dre) * 0.5;
    const double diff = 1.0 - a;
    const double q = diff * diff + b2;
    return q < 1.0 - 1e-9;
}

// Returns 0 for land, otherwise the escape step (1..1000).
inline int classify(double x, double y) {
    // First step is z = c; escape iff |c| > 2.
    if (x * x + y * y > 4.0) {
        return 1;
    }
    // Period-2 bulb: disk |c + 1| < 1/4, with a safety margin.
    const double dx = x + 1.0;
    if (dx * dx + y * y < 0.0625 - 1e-9) {
        return 0;
    }
    double re = 0.0;
    double im = 0.0;
    for (int step = 1; step <= kMaxIter; ++step) {
        const double new_re = re * re - im * im + x;
        const double new_im = 2.0 * re * im + y;
        if (new_re * new_re + new_im * new_im > 4.0) {
            return step;
        }
        re = new_re;
        im = new_im;
        // Points still present after 20 steps are either interior or
        // near the boundary.  Test the main cardioid once here; most
        // water points have already escaped by then.
        if (step == 20 && in_main_cardioid(x, y)) {
            return 0;
        }
    }
    return 0;
}

inline int find_root(std::vector<int> &parent, int x) {
    int root = x;
    while (parent[root] != root) {
        root = parent[root];
    }
    while (parent[x] != x) {
        const int nxt = parent[x];
        parent[x] = root;
        x = nxt;
    }
    return root;
}

struct IslandAgg {
    int size;
    int left;
    int right;
    int top;
    int bottom;
};

}  // namespace

int main() {
    // Classify only the upper half (rows 0..10240); the lower half is
    // the conjugate mirror and has identical land / escape counts.
    std::vector<std::uint8_t> land_half(
        static_cast<std::size_t>(kHalfRows) * kCols);

    std::uint64_t land_half_count = 0;
    std::uint64_t water_half_sum = 0;
#pragma omp parallel for reduction(+:land_half_count, water_half_sum) schedule(static)
    for (int i = 0; i < kHalfRows; ++i) {
        const double y = static_cast<double>(kAxisRow - i) / 8192.0;
        double x = -2.0;
        std::uint8_t *row = land_half.data() +
                            static_cast<std::size_t>(i) * kCols;
        for (int j = 0; j < kCols; ++j) {
            const int cnt = classify(x, y);
            if (cnt == 0) {
                row[j] = 1;
                ++land_half_count;
            } else {
                row[j] = 0;
                water_half_sum += static_cast<std::uint64_t>(cnt);
            }
            x += kStep;
        }
    }

    // Axis row counted twice by doubling the half; recompute it once.
    std::uint64_t land_axis = 0;
    std::uint64_t water_axis = 0;
    {
        double x = -2.0;
        const double y = 0.0;
        for (int j = 0; j < kCols; ++j) {
            const int cnt = classify(x, y);
            if (cnt == 0) {
                ++land_axis;
            } else {
                water_axis += static_cast<std::uint64_t>(cnt);
            }
            x += kStep;
        }
    }
    const std::uint64_t land_total = 2 * land_half_count - land_axis;
    const std::uint64_t water_total = 2 * water_half_sum - water_axis;

    // Single streaming pass over the full grid (mirroring the stored
    // half) labelling 4-connected land components.  Only the previous
    // row of labels is kept; disjoint-set aggregates carry size and
    // bounding box for each component.
    std::vector<int> parent;
    std::vector<IslandAgg> agg;
    parent.reserve(1 << 20);
    agg.reserve(1 << 20);

    std::vector<int> prev_row(kCols, -1);
    std::vector<int> cur_row(kCols, -1);
    std::uint64_t island_count = 0;

    for (int i = 0; i < kRows; ++i) {
        const int src = (i <= kAxisRow) ? i : (kRows - 1 - i);
        const std::uint8_t *row = land_half.data() +
                                  static_cast<std::size_t>(src) * kCols;
        for (int j = 0; j < kCols; ++j) {
            if (row[j] == 0) {
                cur_row[j] = -1;
                continue;
            }
            const int left = (j > 0) ? cur_row[j - 1] : -1;
            const int up = (i > 0) ? prev_row[j] : -1;
            if (left == -1 && up == -1) {
                const int id = static_cast<int>(parent.size());
                parent.push_back(id);
                agg.push_back(IslandAgg{1, j, j, i, i});
                cur_row[j] = id;
                ++island_count;
            } else if (up == -1) {
                // left is a root (it was made a root when set).
                IslandAgg &a = agg[left];
                ++a.size;
                if (j < a.left) a.left = j;
                if (j > a.right) a.right = j;
                if (i < a.top) a.top = i;
                if (i > a.bottom) a.bottom = i;
                cur_row[j] = left;
            } else if (left == -1) {
                const int root = find_root(parent, up);
                IslandAgg &a = agg[root];
                ++a.size;
                if (j < a.left) a.left = j;
                if (j > a.right) a.right = j;
                if (i < a.top) a.top = i;
                if (i > a.bottom) a.bottom = i;
                cur_row[j] = root;
            } else {
                const int rl = left;  // root
                const int ru = find_root(parent, up);
                if (rl == ru) {
                    IslandAgg &a = agg[rl];
                    ++a.size;
                    if (j < a.left) a.left = j;
                    if (j > a.right) a.right = j;
                    if (i < a.top) a.top = i;
                    if (i > a.bottom) a.bottom = i;
                    cur_row[j] = rl;
                } else {
                    // Union by aggregate size; rl becomes the root.
                    int root = rl;
                    int other = ru;
                    if (agg[root].size < agg[other].size) {
                        std::swap(root, other);
                    }
                    parent[other] = root;
                    IslandAgg &a = agg[root];
                    const IslandAgg &b = agg[other];
                    a.size += b.size;
                    if (b.left < a.left) a.left = b.left;
                    if (b.right > a.right) a.right = b.right;
                    if (b.top < a.top) a.top = b.top;
                    if (b.bottom > a.bottom) a.bottom = b.bottom;
                    ++a.size;
                    if (j < a.left) a.left = j;
                    if (j > a.right) a.right = j;
                    if (i < a.top) a.top = i;
                    if (i > a.bottom) a.bottom = i;
                    cur_row[j] = root;
                    --island_count;
                }
            }
        }
        std::swap(prev_row, cur_row);
    }

    std::vector<IslandAgg> islands;
    islands.reserve(static_cast<std::size_t>(island_count));
    std::uint64_t single_count = 0;
    for (std::size_t id = 0; id < parent.size(); ++id) {
        if (parent[id] == static_cast<int>(id)) {
            if (agg[id].size == 1) {
                ++single_count;
            }
            islands.push_back(agg[id]);
        }
    }

    std::sort(islands.begin(), islands.end(),
              [](const IslandAgg &a, const IslandAgg &b) {
                  if (a.size != b.size) return a.size > b.size;
                  if (a.top != b.top) return a.top < b.top;
                  return a.left < b.left;
              });

    {
        std::ofstream out("islands.csv");
        out << "size,left,right,top,bottom\n";
        const std::size_t take = std::min<std::size_t>(200, islands.size());
        for (std::size_t k = 0; k < take; ++k) {
            out << islands[k].size << ',' << islands[k].left << ','
                << islands[k].right << ',' << islands[k].top << ','
                << islands[k].bottom << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"land\": " << land_total << ", \"islands\": "
            << island_count << ", \"single\": " << single_count
            << ", \"total\": " << water_total << "}\n";
    }
    return 0;
}
