#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <omp.h>

static inline int find_root(std::vector<int> &parent, int x) {
    int r = x;
    while (parent[r] != r) r = parent[r];
    while (parent[x] != r) {
        int nxt = parent[x];
        parent[x] = r;
        x = nxt;
    }
    return r;
}

int main() {
    const int COLS = 20480;
    const int HALF_ROWS = 10241; // rows 0..10240
    const int AXIS = 10240;

    std::vector<std::uint8_t> land(static_cast<std::size_t>(HALF_ROWS) * static_cast<std::size_t>(COLS), 0);

    std::vector<std::uint64_t> thread_sum(static_cast<std::size_t>(omp_get_max_threads()), 0);
    std::uint64_t axis_sum = 0;
    std::uint64_t upper_land = 0;
    std::uint64_t axis_land = 0;

    // Compute rows 0..10239 in parallel, axis row separately.
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        std::uint64_t local_sum = 0;
        std::uint64_t local_land = 0;
        #pragma omp for schedule(static)
        for (int i = 0; i < AXIS; ++i) {
            double y = (10240.0 - static_cast<double>(i)) / 8192.0;
            std::size_t base = static_cast<std::size_t>(i) * static_cast<std::size_t>(COLS);
            bool can_special = (y >= -0.5 && y <= 0.5);
            for (int j = 0; j < COLS; ++j) {
                double x = -2.0 + static_cast<double>(j) / 8192.0;
                bool is_land = false;
                bool special = false;
                if (can_special) {
                    if (x >= -1.25 && x <= -0.75) {
                        double dx = x + 1.0;
                        double v = dx * dx + y * y;
                        if (v < 0.0625 - 1e-12) { is_land = true; special = true; }
                    }
                    if (!special && x >= -0.75 && x <= 0.25) {
                        double a = x - 0.25;
                        double r2 = a * a + y * y;
                        double r = std::sqrt(r2);
                        if (2.0 * r2 < r - a - 1e-12) { is_land = true; special = true; }
                    }
                }
                if (!special) {
                    double re = 0.0, im = 0.0;
                    int esc = 0;
                    for (int step = 1; step <= 1000; ++step) {
                        double new_re = re * re - im * im + x;
                        double new_im = 2.0 * re * im + y;
                        re = new_re;
                        im = new_im;
                        if (re * re + im * im > 4.0) { esc = step; break; }
                    }
                    if (esc == 0) is_land = true;
                    else local_sum += static_cast<std::uint64_t>(esc);
                }
                if (is_land) {
                    land[base + static_cast<std::size_t>(j)] = 1;
                    ++local_land;
                }
            }
        }
        #pragma omp critical
        {
            thread_sum[static_cast<std::size_t>(tid)] += local_sum;
            upper_land += local_land;
        }
    }

    // Axis row y = 0
    {
        std::size_t base = static_cast<std::size_t>(AXIS) * static_cast<std::size_t>(COLS);
        for (int j = 0; j < COLS; ++j) {
            double x = -2.0 + static_cast<double>(j) / 8192.0;
            bool is_land = false;
            bool special = false;
            if (x >= -1.25 && x <= -0.75) {
                double dx = x + 1.0;
                if (dx * dx < 0.0625 - 1e-12) { is_land = true; special = true; }
            }
            if (!special && x >= -0.75 && x <= 0.25) {
                double a = x - 0.25;
                double r2 = a * a;
                double r = std::sqrt(r2);
                if (2.0 * r2 < r - a - 1e-12) { is_land = true; special = true; }
            }
            if (!special) {
                double re = 0.0, im = 0.0;
                int esc = 0;
                for (int step = 1; step <= 1000; ++step) {
                    double new_re = re * re - im * im + x;
                    double new_im = 2.0 * re * im + 0.0;
                    re = new_re;
                    im = new_im;
                    if (re * re + im * im > 4.0) { esc = step; break; }
                }
                if (esc == 0) is_land = true;
                else axis_sum += static_cast<std::uint64_t>(esc);
            }
            if (is_land) {
                land[base + static_cast<std::size_t>(j)] = 1;
                ++axis_land;
            }
        }
    }

    std::uint64_t upper_sum = 0;
    for (std::uint64_t v : thread_sum) upper_sum += v;
    std::uint64_t total_water = 2 * upper_sum + axis_sum;
    std::uint64_t land_total = 2 * upper_land + axis_land;

    // Single-pass labeling of upper half.
    std::vector<int> parent;
    parent.reserve(1 << 20);
    parent.push_back(0); // dummy index 0
    std::vector<int> sz;
    sz.push_back(0);
    std::vector<int> topv;
    topv.push_back(0);
    std::vector<int> botv;
    botv.push_back(0);
    std::vector<int> leftv;
    leftv.push_back(0);
    std::vector<int> rightv;
    rightv.push_back(0);
    std::vector<int> axis_cnt;
    axis_cnt.push_back(0);

    std::vector<int> prev(COLS, 0), cur(COLS, 0);

    auto make_label = [&](int i, int j) -> int {
        int id = static_cast<int>(parent.size());
        parent.push_back(id);
        sz.push_back(1);
        topv.push_back(i);
        botv.push_back(i);
        leftv.push_back(j);
        rightv.push_back(j);
        axis_cnt.push_back(i == AXIS ? 1 : 0);
        return id;
    };

    for (int i = 0; i < HALF_ROWS; ++i) {
        std::size_t base = static_cast<std::size_t>(i) * static_cast<std::size_t>(COLS);
        for (int j = 0; j < COLS; ++j) {
            if (land[base + static_cast<std::size_t>(j)] == 0) {
                cur[static_cast<std::size_t>(j)] = 0;
                continue;
            }
            int left = (j > 0) ? cur[static_cast<std::size_t>(j - 1)] : 0;
            int up = prev[static_cast<std::size_t>(j)];
            if (left == 0 && up == 0) {
                cur[static_cast<std::size_t>(j)] = make_label(i, j);
            } else if (left != 0 && up != 0) {
                int rl = find_root(parent, left);
                int ru = find_root(parent, up);
                if (rl == ru) {
                    // add this point to the component
                    ++sz[static_cast<std::size_t>(rl)];
                    if (i < topv[static_cast<std::size_t>(rl)]) topv[static_cast<std::size_t>(rl)] = i;
                    if (i > botv[static_cast<std::size_t>(rl)]) botv[static_cast<std::size_t>(rl)] = i;
                    if (j < leftv[static_cast<std::size_t>(rl)]) leftv[static_cast<std::size_t>(rl)] = j;
                    if (j > rightv[static_cast<std::size_t>(rl)]) rightv[static_cast<std::size_t>(rl)] = j;
                    if (i == AXIS) ++axis_cnt[static_cast<std::size_t>(rl)];
                    cur[static_cast<std::size_t>(j)] = rl;
                } else {
                    // union by size: attach smaller into larger
                    if (sz[static_cast<std::size_t>(rl)] < sz[static_cast<std::size_t>(ru)]) {
                        std::swap(rl, ru);
                    }
                    // rl is larger root, ru merges into rl, then add point
                    parent[static_cast<std::size_t>(ru)] = rl;
                    sz[static_cast<std::size_t>(rl)] += sz[static_cast<std::size_t>(ru)];
                    if (topv[static_cast<std::size_t>(ru)] < topv[static_cast<std::size_t>(rl)]) topv[static_cast<std::size_t>(rl)] = topv[static_cast<std::size_t>(ru)];
                    if (botv[static_cast<std::size_t>(ru)] > botv[static_cast<std::size_t>(rl)]) botv[static_cast<std::size_t>(rl)] = botv[static_cast<std::size_t>(ru)];
                    if (leftv[static_cast<std::size_t>(ru)] < leftv[static_cast<std::size_t>(rl)]) leftv[static_cast<std::size_t>(rl)] = leftv[static_cast<std::size_t>(ru)];
                    if (rightv[static_cast<std::size_t>(ru)] > rightv[static_cast<std::size_t>(rl)]) rightv[static_cast<std::size_t>(rl)] = rightv[static_cast<std::size_t>(ru)];
                    axis_cnt[static_cast<std::size_t>(rl)] += axis_cnt[static_cast<std::size_t>(ru)];
                    ++sz[static_cast<std::size_t>(rl)];
                    if (i < topv[static_cast<std::size_t>(rl)]) topv[static_cast<std::size_t>(rl)] = i;
                    if (i > botv[static_cast<std::size_t>(rl)]) botv[static_cast<std::size_t>(rl)] = i;
                    if (j < leftv[static_cast<std::size_t>(rl)]) leftv[static_cast<std::size_t>(rl)] = j;
                    if (j > rightv[static_cast<std::size_t>(rl)]) rightv[static_cast<std::size_t>(rl)] = j;
                    if (i == AXIS) ++axis_cnt[static_cast<std::size_t>(rl)];
                    cur[static_cast<std::size_t>(j)] = rl;
                }
            } else {
                int r = find_root(parent, left != 0 ? left : up);
                ++sz[static_cast<std::size_t>(r)];
                if (i < topv[static_cast<std::size_t>(r)]) topv[static_cast<std::size_t>(r)] = i;
                if (i > botv[static_cast<std::size_t>(r)]) botv[static_cast<std::size_t>(r)] = i;
                if (j < leftv[static_cast<std::size_t>(r)]) leftv[static_cast<std::size_t>(r)] = j;
                if (j > rightv[static_cast<std::size_t>(r)]) rightv[static_cast<std::size_t>(r)] = j;
                if (i == AXIS) ++axis_cnt[static_cast<std::size_t>(r)];
                cur[static_cast<std::size_t>(j)] = r;
            }
        }
        prev.swap(cur);
    }

    struct Island { std::uint64_t size; int left; int right; int top; int bottom; };
    std::vector<Island> islands;
    islands.reserve(1024);
    std::uint64_t single = 0;

    for (std::size_t id = 1; id < parent.size(); ++id) {
        if (parent[id] != static_cast<int>(id)) continue; // not root
        int s = sz[id];
        int tp = topv[id];
        int bt = botv[id];
        int lf = leftv[id];
        int rt = rightv[id];
        int ac = axis_cnt[id];
        if (ac > 0) {
            std::uint64_t full_size = 2ULL * static_cast<std::uint64_t>(s) - static_cast<std::uint64_t>(ac);
            islands.push_back(Island{full_size, lf, rt, tp, 20480 - tp});
            if (full_size == 1) ++single;
        } else {
            islands.push_back(Island{static_cast<std::uint64_t>(s), lf, rt, tp, bt});
            islands.push_back(Island{static_cast<std::uint64_t>(s), lf, rt, 20480 - bt, 20480 - tp});
            if (s == 1) single += 2;
        }
    }

    std::sort(islands.begin(), islands.end(), [](const Island &a, const Island &b) {
        if (a.size != b.size) return a.size > b.size;
        if (a.top != b.top) return a.top < b.top;
        return a.left < b.left;
    });

    {
        std::FILE *f = std::fopen("islands.csv", "w");
        std::fprintf(f, "size,left,right,top,bottom\n");
        std::size_t n = islands.size() < 200 ? islands.size() : 200;
        for (std::size_t k = 0; k < n; ++k) {
            std::fprintf(f, "%llu,%d,%d,%d,%d\n",
                         static_cast<unsigned long long>(islands[k].size),
                         islands[k].left, islands[k].right, islands[k].top, islands[k].bottom);
        }
        std::fclose(f);
    }
    {
        std::FILE *f = std::fopen("results.json", "w");
        std::fprintf(f, "{\"land\": %llu, \"islands\": %llu, \"single\": %llu, \"total\": %llu}\n",
                     static_cast<unsigned long long>(land_total),
                     static_cast<unsigned long long>(islands.size()),
                     static_cast<unsigned long long>(single),
                     static_cast<unsigned long long>(total_water));
        std::fclose(f);
    }
    return 0;
}
