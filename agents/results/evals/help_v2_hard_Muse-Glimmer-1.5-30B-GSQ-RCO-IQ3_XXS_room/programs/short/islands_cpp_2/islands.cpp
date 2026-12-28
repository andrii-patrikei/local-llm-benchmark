#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstdio>

namespace {
constexpr int COLS = 20480;
constexpr int ROWS = 20481;
constexpr int MAX_ITER = 1000;

struct Run {
    std::uint16_t left;
    std::uint16_t right;
    std::uint16_t top;
};

struct PrevRun {
    std::int32_t id;
    std::int32_t left;
    std::int32_t right;
};

}

int main() {
    const std::size_t N = static_cast<std::size_t>(COLS) * static_cast<std::size_t>(ROWS);
    std::vector<std::uint8_t> land_bits((N + 7) / 8, 0);

    std::uint64_t water_total = 0;
    std::uint64_t land_count = 0;

    // Compute land/water and the water escape-count sum in parallel.
    // is_land is split here into a version that also returns the escape count,
    // implemented inline below via a lambda-like loop in the parallel region.
    // To keep the exact iteration order, the loop is written directly here.
#pragma omp parallel reduction(+:water_total) reduction(+:land_count)
    {
        // Local history buffers are declared inside the loop body.
#pragma omp for schedule(static)
        for (int i = 0; i < ROWS; ++i) {
            double y = (10240 - i) / 8192.0;
            std::size_t row_base = static_cast<std::size_t>(i) * COLS;
            for (int j = 0; j < COLS; ++j) {
                double x = -2.0 + j / 8192.0;

                bool land = false;
                int esc = 0;

                // Analytic interior tests (safe margin).
                bool analytic = false;
                {
                    double dx = x - 0.25;
                    double q = dx * dx + y * y;
                    if (q * (q + dx) < (y * y) * 0.25 - 1e-10) analytic = true;
                }
                if (!analytic) {
                    double dx = x + 1.0;
                    if (dx * dx + y * y < 0.0625 - 1e-12) analytic = true;
                }

                if (analytic) {
                    land = true;
                } else {
                    double re = 0.0;
                    double im = 0.0;
                    double hist_re[32] = {};
                    double hist_im[32] = {};
                    bool decided = false;
                    for (int iter = 1; iter <= MAX_ITER; ++iter) {
                        double new_re = re * re - im * im + x;
                        double new_im = 2.0 * re * im + y;
                        re = new_re;
                        im = new_im;
                        if (new_re * new_re + new_im * new_im > 4.0) {
                            esc = iter;
                            decided = true;
                            land = false;
                            break;
                        }
                        if ((iter & 7) == 0) {
                            for (int k = 0; k < 32; ++k) {
                                if (hist_re[k] == new_re && hist_im[k] == new_im) {
                                    decided = true;
                                    land = true;
                                    break;
                                }
                            }
                            if (decided) break;
                        }
                        hist_re[(iter - 1) & 31] = new_re;
                        hist_im[(iter - 1) & 31] = new_im;
                    }
                    if (!decided) land = true;
                }

                if (land) {
                    ++land_count;
                    std::size_t idx = row_base + static_cast<std::size_t>(j);
                    land_bits[idx >> 3] |= static_cast<std::uint8_t>(1u << (idx & 7));
                } else {
                    water_total += static_cast<std::uint64_t>(esc);
                }
            }
        }
    }

    // Run-length encoding, row by row, unioning overlapping runs.
    std::vector<Run> runs;
    runs.reserve(4000000);
    std::vector<PrevRun> prev;
    std::vector<PrevRun> cur;
    std::vector<std::int32_t> dsu_parent;
    auto find_root = [&](std::int32_t x) -> std::int32_t {
        std::int32_t r = x;
        while (dsu_parent[r] != r) r = dsu_parent[r];
        while (dsu_parent[x] != x) {
            std::int32_t nxt = dsu_parent[x];
            dsu_parent[x] = r;
            x = nxt;
        }
        return r;
    };

    for (int i = 0; i < ROWS; ++i) {
        cur.clear();
        std::size_t row_base = static_cast<std::size_t>(i) * COLS;
        int j = 0;
        while (j < COLS) {
            // Skip water.
            while (j < COLS) {
                std::size_t idx = row_base + static_cast<std::size_t>(j);
                if ((land_bits[idx >> 3] >> (idx & 7)) & 1u) break;
                ++j;
            }
            if (j >= COLS) break;
            int start = j;
            while (j < COLS) {
                std::size_t idx = row_base + static_cast<std::size_t>(j);
                if (!((land_bits[idx >> 3] >> (idx & 7)) & 1u)) break;
                ++j;
            }
            int end = j - 1;
            std::int32_t id = static_cast<std::int32_t>(runs.size());
            runs.push_back(Run{static_cast<std::uint16_t>(start),
                               static_cast<std::uint16_t>(end),
                               static_cast<std::uint16_t>(i)});
            dsu_parent.push_back(id);
            cur.push_back(PrevRun{id, start, end});

            // Union with overlapping runs in the previous row.
            std::size_t p = 0;
            while (p < prev.size() && prev[p].right < start) ++p;
            for (; p < prev.size() && prev[p].left <= end; ++p) {
                std::int32_t a = find_root(id);
                std::int32_t b = find_root(prev[p].id);
                if (a != b) dsu_parent[a] = b;
            }
        }
        prev.swap(cur);
    }

    const std::size_t nruns = runs.size();
    std::vector<std::uint64_t> agg_size(nruns, 0);
    std::vector<std::int32_t> agg_left(nruns, COLS);
    std::vector<std::int32_t> agg_right(nruns, -1);
    std::vector<std::int32_t> agg_top(nruns, ROWS);
    std::vector<std::int32_t> agg_bottom(nruns, -1);
    std::vector<char> seen(nruns, 0);

    std::uint64_t island_count = 0;
    std::uint64_t single_count = 0;

    for (std::size_t k = 0; k < nruns; ++k) {
        std::int32_t root = find_root(static_cast<std::int32_t>(k));
        std::int32_t l = runs[k].left;
        std::int32_t r = runs[k].right;
        std::int32_t t = runs[k].top;
        std::uint64_t len = static_cast<std::uint64_t>(r - l + 1);
        if (!seen[root]) {
            seen[root] = 1;
            ++island_count;
            agg_size[root] = len;
            agg_left[root] = l;
            agg_right[root] = r;
            agg_top[root] = t;
            agg_bottom[root] = t;
        } else {
            agg_size[root] += len;
            if (l < agg_left[root]) agg_left[root] = l;
            if (r > agg_right[root]) agg_right[root] = r;
            if (t < agg_top[root]) agg_top[root] = t;
            if (t > agg_bottom[root]) agg_bottom[root] = t;
        }
    }
    for (std::size_t k = 0; k < nruns; ++k) {
        if (seen[k] && agg_size[k] == 1) ++single_count;
    }

    struct Island {
        std::uint64_t size;
        std::int32_t left;
        std::int32_t right;
        std::int32_t top;
        std::int32_t bottom;
    };
    std::vector<Island> islands;
    islands.reserve(island_count);
    for (std::size_t k = 0; k < nruns; ++k) {
        if (seen[k]) {
            islands.push_back(Island{agg_size[k], agg_left[k], agg_right[k], agg_top[k], agg_bottom[k]});
        }
    }
    std::sort(islands.begin(), islands.end(), [](const Island& a, const Island& b) {
        if (a.size != b.size) return a.size > b.size;
        if (a.top != b.top) return a.top < b.top;
        return a.left < b.left;
    });

    {
        std::FILE* f = std::fopen("islands.csv", "w");
        std::fprintf(f, "size,left,right,top,bottom\n");
        std::size_t lim = islands.size() < 200 ? islands.size() : 200;
        for (std::size_t k = 0; k < lim; ++k) {
            std::fprintf(f, "%llu,%d,%d,%d,%d\n",
                         static_cast<unsigned long long>(islands[k].size),
                         islands[k].left, islands[k].right, islands[k].top, islands[k].bottom);
        }
        std::fclose(f);
    }
    {
        std::FILE* f = std::fopen("results.json", "w");
        std::fprintf(f, "{\"land\": %llu, \"islands\": %llu, \"single\": %llu, \"total\": %llu}\n",
                     static_cast<unsigned long long>(land_count),
                     static_cast<unsigned long long>(island_count),
                     static_cast<unsigned long long>(single_count),
                     static_cast<unsigned long long>(water_total));
        std::fclose(f);
    }
    return 0;
}
