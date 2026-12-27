// Counts the islands of the Mandelbrot set on a 20480 x 20481 grid.
//
// Grid: column j (0..20479) at x = -2 + j/8192, row i (0..20480) at
// y = (10240 - i)/8192.  A point is land when z = z*z + c (z starting at 0)
// never satisfies |z| > 2 within steps 1..1000.  Neighbours are direct
// side-by-side or above/below.  Writes islands.csv (200 largest islands)
// and results.json.
//
// Only the standard library and OpenMP are used.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

#include <omp.h>

namespace {

const int COLS = 20480;
const int ROWS = 20481;
const int AXIS_ROW = 10240;   // row with y = 0
const int MAX_STEPS = 1000;

// Exact classification of one point, in the required operation order.
// Fast shortcuts that cannot change the answer:
//  - |c|^2 > 4 means z1 = c already escapes at step 1 (same arithmetic).
//  - if an iterate equals an earlier iterate bit for bit (period 1 or 2),
//    the orbit repeats forever and can never escape, so the point is land.
// The set is symmetric about the real axis: the orbit of x - i*y is the
// complex conjugate of the orbit of x + i*y, so row 20480 - i classifies
// exactly like row i (negation is exact in double precision).
bool is_land(double x, double y) {
    if (x * x + y * y > 4.0) {
        return false;               // escapes at step 1
    }
    double re = 0.0, im = 0.0;      // z_{s-1}, starts as z_0 = 0
    double p2_re = 0.0, p2_im = 0.0; // z_{s-2}
    for (int s = 1; s <= MAX_STEPS; ++s) {
        double old_re = re, old_im = im; // z_{s-1}
        double nre = re * re - im * im + x;
        double nim = 2.0 * re * im + y;
        re = nre; im = nim;             // z_s
        if (re * re + im * im > 4.0) {
            return false;               // escaped
        }
        if (re == old_re && im == old_im) {
            return true;                // fixed point, never escapes
        }
        if (s >= 2 && re == p2_re && im == p2_im) {
            return true;                // period 2 cycle, never escapes
        }
        p2_re = old_re; p2_im = old_im; // z_{s-1} becomes z_{s-2}
    }
    return true;
}

struct Island {
    long long size;
    int left, right, top, bottom;
};

struct PRun {          // a maximal horizontal run of land in one row
    int start;
    int end;
    int id;
};

struct Stats {         // accumulated per union-find component
    long long size;
    int left, right, top, bottom;
};

int find_root(std::vector<int>& parent, int x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

} // namespace

int main() {
    // ---- step 1: classify every grid point ----
    std::vector<uint8_t> mask((size_t)COLS * (size_t)ROWS, 0);
    long long land_count = 0;

#pragma omp parallel for schedule(static) reduction(+:land_count)
    for (int i = 0; i <= AXIS_ROW; ++i) {
        const double y = (double)(AXIS_ROW - i) / 8192.0;
        uint8_t* dst = mask.data() + (size_t)i * (size_t)COLS;
        long long cnt = 0;
        for (int j = 0; j < COLS; ++j) {
            const double x = -2.0 + (double)j / 8192.0;
            if (is_land(x, y)) {
                dst[j] = 1;
                ++cnt;
            }
        }
        if (i < AXIS_ROW) {
            // mirror row: same classification (conjugate symmetry)
            std::memcpy(mask.data() + (size_t)(ROWS - 1 - i) * (size_t)COLS,
                        dst, (size_t)COLS);
            land_count += 2 * cnt;
        } else {
            land_count += cnt;
        }
    }

    // ---- step 2: connected components via row runs + union-find ----
    std::vector<PRun> prev_runs, cur_runs;
    std::vector<int> parent;
    std::vector<Stats> stats;
    parent.reserve(1 << 16);
    stats.reserve(1 << 16);

    for (int i = 0; i < ROWS; ++i) {
        const uint8_t* rowp = mask.data() + (size_t)i * (size_t)COLS;
        cur_runs.clear();
        for (int j = 0; j < COLS;) {
            if (rowp[j] != 0) {
                int s = j;
                while (j < COLS && rowp[j] != 0) {
                    ++j;
                }
                PRun r;
                r.start = s;
                r.end = j - 1;
                r.id = -1;
                cur_runs.push_back(r);
            } else {
                ++j;
            }
        }

        for (size_t k = 0; k < cur_runs.size(); ++k) {
            const int id = (int)parent.size();
            parent.push_back(id);
            Stats st;
            st.size = (long long)(cur_runs[k].end - cur_runs[k].start) + 1;
            st.left = cur_runs[k].start;
            st.right = cur_runs[k].end;
            st.top = i;
            st.bottom = i;
            stats.push_back(st);
            cur_runs[k].id = id;
        }

        // union with the runs of the previous row that overlap.
        // A previous run may overlap several current runs, so the pointer a
        // is only advanced when the run cannot reach the next current run.
        size_t a = 0;
        for (size_t b = 0; b < cur_runs.size(); ++b) {
            const int s = cur_runs[b].start;
            const int e = cur_runs[b].end;
            const int next_start =
                (b + 1 < cur_runs.size()) ? cur_runs[b + 1].start : COLS;
            while (a < prev_runs.size() && prev_runs[a].end < s) {
                ++a;
            }
            while (a < prev_runs.size() && prev_runs[a].start <= e) {
                const int r1 = find_root(parent, prev_runs[a].id);
                const int r2 = find_root(parent, cur_runs[b].id);
                if (r1 != r2) {
                    if (stats[r1].size < stats[r2].size) {
                        parent[r1] = r2;
                        Stats& big = stats[r2];
                        Stats& small = stats[r1];
                        big.size += small.size;
                        if (small.left < big.left) big.left = small.left;
                        if (small.right > big.right) big.right = small.right;
                        if (small.top < big.top) big.top = small.top;
                        if (small.bottom > big.bottom) big.bottom = small.bottom;
                    } else {
                        parent[r2] = r1;
                        Stats& big = stats[r1];
                        Stats& small = stats[r2];
                        big.size += small.size;
                        if (small.left < big.left) big.left = small.left;
                        if (small.right > big.right) big.right = small.right;
                        if (small.top < big.top) big.top = small.top;
                        if (small.bottom > big.bottom) big.bottom = small.bottom;
                    }
                }
                if (prev_runs[a].end >= next_start) {
                    break;   // keep a: this run may still touch the next run
                }
                ++a;
            }
        }

        prev_runs.swap(cur_runs);
    }

    // ---- step 3: collect island statistics ----
    std::vector<Island> islands;
    long long island_count = 0;
    long long single_count = 0;
    for (size_t k = 0; k < parent.size(); ++k) {
        if (find_root(parent, (int)k) == (int)k) {
            ++island_count;
            if (stats[k].size == 1) {
                ++single_count;
            }
            Island isl;
            isl.size = stats[k].size;
            isl.left = stats[k].left;
            isl.right = stats[k].right;
            isl.top = stats[k].top;
            isl.bottom = stats[k].bottom;
            islands.push_back(isl);
        }
    }

    std::sort(islands.begin(), islands.end(), [](const Island& a, const Island& b) {
        if (a.size != b.size) return a.size > b.size;
        if (a.top != b.top) return a.top < b.top;
        if (a.left != b.left) return a.left < b.left;
        if (a.right != b.right) return a.right < b.right;
        return a.bottom < b.bottom;
    });

    // ---- step 4: write the result files ----
    {
        FILE* f = std::fopen("islands.csv", "w");
        if (f == nullptr) {
            std::fprintf(stderr, "cannot open islands.csv\n");
            return 1;
        }
        std::fprintf(f, "size,left,right,top,bottom\n");
        size_t n = islands.size() < 200 ? islands.size() : 200;
        for (size_t k = 0; k < n; ++k) {
            std::fprintf(f, "%lld,%d,%d,%d,%d\n", islands[k].size,
                         islands[k].left, islands[k].right,
                         islands[k].top, islands[k].bottom);
        }
        std::fclose(f);
    }

    {
        const long long total_points = (long long)COLS * (long long)ROWS;
        FILE* f = std::fopen("results.json", "w");
        if (f == nullptr) {
            std::fprintf(stderr, "cannot open results.json\n");
            return 1;
        }
        std::fprintf(f, "{\"land\": %lld, \"islands\": %lld, \"single\": %lld, "
                        "\"total\": %lld}\n",
                     land_count, island_count, single_count,
                     total_points - land_count);
        std::fclose(f);
    }

    return 0;
}