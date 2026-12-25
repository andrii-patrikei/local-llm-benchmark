#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>

namespace {

struct Run {
    int row;
    int left;
    int right;
    int parent;
    int sz;
};

int find_root(std::vector<Run> &runs, int v) {
    int root = v;
    while (runs[root].parent != root) root = runs[root].parent;
    while (runs[v].parent != v) {
        int nxt = runs[v].parent;
        runs[v].parent = root;
        v = nxt;
    }
    return root;
}

void unite(std::vector<Run> &runs, int a, int b) {
    a = find_root(runs, a);
    b = find_root(runs, b);
    if (a == b) return;
    if (runs[a].sz < runs[b].sz) std::swap(a, b);
    runs[b].parent = a;
    runs[a].sz += runs[b].sz;
}

// Returns true if land; otherwise count is escape step.
bool classify(double x, double y, int &count) {
    double dx = x - 0.25;
    double q = dx * dx + y * y;
    if (q * (q + dx) < 0.25 * y * y - 1e-9) {
        count = 0;
        return true;
    }
    double bx = x + 1.0;
    if (bx * bx + y * y < 0.0625 - 1e-9) {
        count = 0;
        return true;
    }
    double re = 0.0;
    double im = 0.0;
    double hist_re[32];
    double hist_im[32];
    for (int step = 1; step <= 1000; ++step) {
        double new_re = re * re - im * im + x;
        double new_im = 2.0 * re * im + y;
        if (new_re * new_re + new_im * new_im > 4.0) {
            count = step;
            return false;
        }
        // Exact repeat => orbit is periodic forever, hence land.
        if (step > 1) {
            int limit = step - 1;
            if (limit > 32) limit = 32;
            for (int k = 1; k <= limit; ++k) {
                int idx = (step - k - 1) % 32;
                if (new_re == hist_re[idx] && new_im == hist_im[idx]) {
                    count = 0;
                    return true;
                }
            }
        }
        hist_re[(step - 1) % 32] = new_re;
        hist_im[(step - 1) % 32] = new_im;
        re = new_re;
        im = new_im;
    }
    count = 0;
    return true;
}

struct Comp {
    long long size;
    int left;
    int right;
    int top;
    int bottom;
};

} // namespace

int main() {
    const int COLS = 20480;
    const int HALF_ROWS = 10241; // rows 0..10240
    std::vector<std::uint8_t> land((size_t)HALF_ROWS * (size_t)COLS);

    long long upper_land = 0;
    long long upper_water = 0;
#pragma omp parallel for schedule(static) reduction(+:upper_land, upper_water)
    for (int i = 0; i < HALF_ROWS; ++i) {
        double y = (10240.0 - (double)i) / 8192.0;
        std::uint8_t *row = &land[(size_t)i * (size_t)COLS];
        for (int j = 0; j < COLS; ++j) {
            double x = -2.0 + (double)j / 8192.0;
            int cnt = 0;
            bool is_land = classify(x, y, cnt);
            row[j] = is_land ? 1 : 0;
            if (is_land) ++upper_land;
            else upper_water += (long long)cnt;
        }
    }

    // Real-axis row separately for doubling correction.
    long long real_land = 0;
    long long real_water = 0;
    for (int j = 0; j < COLS; ++j) {
        double x = -2.0 + (double)j / 8192.0;
        int cnt = 0;
        bool is_land = classify(x, 0.0, cnt);
        if (is_land) ++real_land;
        else real_water += (long long)cnt;
    }
    long long total_land = 2 * upper_land - real_land;
    long long total_water = 2 * upper_water - real_water;

    std::vector<Run> runs;
    runs.reserve(8000000);
    std::vector<int> prev;
    for (int i = 0; i <= 20480; ++i) {
        int src = (i <= 10240) ? i : 20480 - i;
        const std::uint8_t *row = &land[(size_t)src * (size_t)COLS];
        std::vector<int> cur;
        size_t pidx = 0;
        for (int j = 0; j < COLS; ) {
            if (!row[j]) {
                ++j;
                continue;
            }
            int left = j;
            while (j < COLS && row[j]) ++j;
            int right = j - 1;
            int idx = (int)runs.size();
            runs.push_back(Run{i, left, right, idx, 1});
            // Union with previous row runs overlapping [left, right].
            while (pidx < prev.size() && runs[prev[pidx]].right < left) ++pidx;
            for (size_t k = pidx; k < prev.size() && runs[prev[k]].left <= right; ++k) {
                unite(runs, idx, prev[k]);
            }
            cur.push_back(idx);
        }
        prev.swap(cur);
    }

    std::vector<long long> comp_size(runs.size(), 0);
    std::vector<int> comp_left(runs.size(), std::numeric_limits<int>::max());
    std::vector<int> comp_right(runs.size(), std::numeric_limits<int>::min());
    std::vector<int> comp_top(runs.size(), std::numeric_limits<int>::max());
    std::vector<int> comp_bottom(runs.size(), std::numeric_limits<int>::min());
    std::vector<char> seen(runs.size(), 0);
    for (size_t i = 0; i < runs.size(); ++i) {
        int root = find_root(runs, (int)i);
        long long len = (long long)runs[i].right - (long long)runs[i].left + 1;
        if (!seen[root]) {
            seen[root] = 1;
            comp_size[root] = len;
            comp_left[root] = runs[i].left;
            comp_right[root] = runs[i].right;
            comp_top[root] = runs[i].row;
            comp_bottom[root] = runs[i].row;
        } else {
            comp_size[root] += len;
            if (runs[i].left < comp_left[root]) comp_left[root] = runs[i].left;
            if (runs[i].right > comp_right[root]) comp_right[root] = runs[i].right;
            if (runs[i].row < comp_top[root]) comp_top[root] = runs[i].row;
            if (runs[i].row > comp_bottom[root]) comp_bottom[root] = runs[i].row;
        }
    }
    std::vector<Comp> comps;
    comps.reserve(100000);
    long long single = 0;
    for (size_t i = 0; i < runs.size(); ++i) {
        if (!seen[i]) continue;
        comps.push_back(Comp{comp_size[i], comp_left[i], comp_right[i], comp_top[i], comp_bottom[i]});
        if (comp_size[i] == 1) ++single;
    }
    std::sort(comps.begin(), comps.end(), [](const Comp &a, const Comp &b) {
        if (a.size != b.size) return a.size > b.size;
        if (a.top != b.top) return a.top < b.top;
        return a.left < b.left;
    });

    {
        std::ofstream out("islands.csv");
        out << "size,left,right,top,bottom\n";
        size_t n = comps.size() < 200 ? comps.size() : 200;
        for (size_t i = 0; i < n; ++i) {
            out << comps[i].size << ',' << comps[i].left << ',' << comps[i].right << ','
                << comps[i].top << ',' << comps[i].bottom << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"land\": " << total_land << ", \"islands\": " << comps.size()
            << ", \"single\": " << single << ", \"total\": " << total_water << "}\n";
    }
    return 0;
}
