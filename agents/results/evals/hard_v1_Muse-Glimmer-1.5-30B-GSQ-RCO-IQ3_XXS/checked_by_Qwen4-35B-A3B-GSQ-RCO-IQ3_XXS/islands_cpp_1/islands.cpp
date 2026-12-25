#include <algorithm>
#include <cstdint>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>

struct Run {
    int row;
    int left;
    int right;
};

struct Comp {
    long long size;
    int left;
    int right;
    int top;
    int bottom;
};

static int find_root(std::vector<int> &parent, int v) {
    int r = v;
    while (parent[r] != r) r = parent[r];
    while (parent[v] != v) {
        int nxt = parent[v];
        parent[v] = r;
        v = nxt;
    }
    return r;
}

static void unite(std::vector<int> &parent, int a, int b) {
    a = find_root(parent, a);
    b = find_root(parent, b);
    if (a != b) parent[a] = b;
}

int main() {
    const int COLS = 20480;
    const int HALF_ROWS = 10241; // rows 0..10240, y >= 0
    std::vector<unsigned char> land_half(static_cast<std::size_t>(HALF_ROWS) * COLS, 0);
    long long total_half = 0;  // water counts of rows 0..10239 (y > 0)
    long long total_axis = 0;  // water counts of row 10240 (y = 0)

#pragma omp parallel reduction(+: total_half, total_axis)
    {
        std::vector<unsigned char> scratch; // not used, keep simple
        (void)scratch;
#pragma omp for schedule(static)
        for (int i = 0; i < HALF_ROWS; ++i) {
            double y = (10240 - i) / 8192.0;
            unsigned char *row_ptr = &land_half[static_cast<std::size_t>(i) * COLS];
            for (int j = 0; j < COLS; ++j) {
                double x = -2.0 + j / 8192.0;
                bool land = false;
                // Interior tests with a safety margin: only accept when
                // clearly inside, otherwise iterate (safe fallback).
                double a = x - 0.25;
                double q = a * a + y * y;
                if (std::sqrt(q) - (2.0 * q + a) > 1e-10) {
                    land = true; // main cardioid
                } else {
                    double dx = x + 1.0;
                    if (dx * dx + y * y < 0.0625 - 1e-12) {
                        land = true; // period-2 bulb
                    }
                }
                if (!land) {
                    double re = 0.0;
                    double im = 0.0;
                    int escape_step = 0;
                    for (int step = 1; step <= 1000; ++step) {
                        double new_re = re * re - im * im + x;
                        double new_im = 2.0 * re * im + y;
                        if (new_re * new_re + new_im * new_im > 4.0) {
                            escape_step = step;
                            break;
                        }
                        re = new_re;
                        im = new_im;
                    }
                    if (escape_step == 0) {
                        land = true;
                    } else if (i == 10240) {
                        total_axis += escape_step;
                    } else {
                        total_half += escape_step;
                    }
                }
                row_ptr[j] = land ? 1 : 0;
            }
        }
    }

    // Build runs for all rows, using symmetry for rows below the real axis.
    std::vector<Run> runs;
    runs.reserve(4000000);
    std::vector<int> parent;
    std::vector<int> prev_ids;
    std::vector<Run> prev_runs;
    long long land_total = 0;

    for (int i = 0; i <= 20480; ++i) {
        int src = (i <= 10240) ? i : (20480 - i);
        const unsigned char *row_ptr = &land_half[static_cast<std::size_t>(src) * COLS];
        std::vector<int> cur_ids;
        int j = 0;
        while (j < COLS) {
            if (!row_ptr[j]) {
                ++j;
                continue;
            }
            int left = j;
            while (j < COLS && row_ptr[j]) ++j;
            int right = j - 1;
            int id = static_cast<int>(runs.size());
            runs.push_back(Run{i, left, right});
            parent.push_back(id);
            cur_ids.push_back(id);
            land_total += static_cast<long long>(right - left + 1);
            // Union with overlapping runs in the previous row.
            std::size_t p = 0;
            while (p < prev_ids.size() && prev_runs[p].right < left) ++p;
            for (; p < prev_ids.size() && prev_runs[p].left <= right; ++p) {
                unite(parent, id, prev_ids[p]);
            }
        }
        prev_ids = cur_ids;
        prev_runs.clear();
        prev_runs.reserve(cur_ids.size());
        for (int id : cur_ids) prev_runs.push_back(runs[static_cast<std::size_t>(id)]);
    }

    std::size_t n_runs = runs.size();
    std::vector<int> roots(n_runs);
    for (std::size_t k = 0; k < n_runs; ++k) roots[k] = find_root(parent, static_cast<int>(k));

    std::vector<int> order(n_runs);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int u, int v) { return roots[static_cast<std::size_t>(u)] < roots[static_cast<std::size_t>(v)]; });

    std::vector<Comp> comps;
    comps.reserve(100000);
    for (std::size_t idx = 0; idx < order.size();) {
        std::size_t j = idx;
        Comp c{0, runs[static_cast<std::size_t>(order[idx])].left,
               runs[static_cast<std::size_t>(order[idx])].right,
               runs[static_cast<std::size_t>(order[idx])].row,
               runs[static_cast<std::size_t>(order[idx])].row};
        while (j < order.size() && roots[static_cast<std::size_t>(order[j])] == roots[static_cast<std::size_t>(order[idx])]) {
            const Run &r = runs[static_cast<std::size_t>(order[j])];
            c.size += static_cast<long long>(r.right - r.left + 1);
            if (r.left < c.left) c.left = r.left;
            if (r.right > c.right) c.right = r.right;
            if (r.row < c.top) c.top = r.row;
            if (r.row > c.bottom) c.bottom = r.row;
            ++j;
        }
        comps.push_back(c);
        idx = j;
    }

    long long islands = static_cast<long long>(comps.size());
    long long single = 0;
    for (const Comp &c : comps) if (c.size == 1) ++single;

    std::sort(comps.begin(), comps.end(), [](const Comp &a, const Comp &b) {
        if (a.size != b.size) return a.size > b.size;
        if (a.top != b.top) return a.top < b.top;
        return a.left < b.left;
    });

    {
        std::ofstream out("islands.csv");
        out << "size,left,right,top,bottom\n";
        std::size_t take = std::min<std::size_t>(comps.size(), 200);
        for (std::size_t k = 0; k < take; ++k) {
            out << comps[k].size << ',' << comps[k].left << ',' << comps[k].right << ','
                << comps[k].top << ',' << comps[k].bottom << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        // Rows 10241..20480 mirror rows 10239..0 (same |y|, conjugate orbit,
        // same escape count), so their water counts double the upper half.
        out << "{\"land\": " << land_total << ", \"islands\": " << islands
            << ", \"single\": " << single << ", \"total\": "
            << (2 * total_half + total_axis) << "}\n";
    }
    return 0;
}
