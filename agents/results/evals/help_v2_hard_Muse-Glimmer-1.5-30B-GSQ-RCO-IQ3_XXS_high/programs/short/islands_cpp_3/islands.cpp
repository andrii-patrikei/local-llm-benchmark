#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>

namespace {

constexpr int COLS = 20480;
constexpr int UPPER_ROWS = 10241; // rows 0..10240
constexpr int ROWS = 20481;
constexpr int MAX_STEPS = 1000;

// Returns 0 for land, otherwise the escape step (1..1000).
inline int compute_point(double x, double y) {
    if (x >= -1.25 && x <= -0.75) {
        double dx = x + 1.0;
        if (dx * dx + y * y < 0.0625 - 1e-6) {
            return 0;
        }
    }
    if (x >= -0.75 && x <= 0.25) {
        double a = 0.25 - x;
        double r2 = a * a + y * y;
        double r = std::sqrt(r2);
        if (2.0 * r2 - r - a < -1e-6) {
            return 0;
        }
    }
    double re = 0.0;
    double im = 0.0;
    double prev_re = 0.0;
    double prev_im = 0.0;
    double buf_re[16];
    double buf_im[16];
    int buf_pos = 0;
    for (int step = 1; step <= MAX_STEPS; ++step) {
        double new_re = re * re - im * im + x;
        double new_im = 2.0 * re * im + y;
        if (new_re * new_re + new_im * new_im > 4.0) {
            return step;
        }
        if (new_re == re && new_im == im) {
            return 0; // fixed point in floating arithmetic
        }
        if (step >= 2 && new_re == prev_re && new_im == prev_im) {
            return 0; // period-2 cycle in floating arithmetic
        }
        if (step > 20) {
            // Check against the last 16 previous values.
            bool cycle = false;
            for (int k = 0; k < 16; ++k) {
                if (new_re == buf_re[k] && new_im == buf_im[k]) {
                    cycle = true;
                    break;
                }
            }
            if (cycle) {
                return 0;
            }
        }
        buf_re[buf_pos] = re;
        buf_im[buf_pos] = im;
        buf_pos = (buf_pos + 1) & 15;
        prev_re = re;
        prev_im = im;
        re = new_re;
        im = new_im;
    }
    return 0; // land
}

struct Run {
    std::uint16_t left;
    std::uint16_t right;
    std::uint16_t row;
};

struct Agg {
    std::uint32_t size = 0;
    std::uint16_t left = 0;
    std::uint16_t right = 0;
    std::uint16_t top = 0;
    std::uint16_t bottom = 0;
    bool seen = false;
};

int find_root(std::vector<int>& parent, int v) {
    int root = v;
    while (parent[root] != root) {
        root = parent[root];
    }
    while (parent[v] != v) {
        int nxt = parent[v];
        parent[v] = root;
        v = nxt;
    }
    return root;
}

void unite(std::vector<int>& parent, int a, int b) {
    int ra = find_root(parent, a);
    int rb = find_root(parent, b);
    if (ra != rb) {
        // Attach smaller under larger (by id) for determinism; size not needed.
        if (ra < rb) {
            parent[rb] = ra;
        } else {
            parent[ra] = rb;
        }
    }
}

} // namespace

int main() {
    // Land bitset for rows 0..10240.
    std::vector<std::uint64_t> bits(
        static_cast<std::size_t>(UPPER_ROWS) * COLS / 64, 0ULL);

    long long total_upper = 0;
    #pragma omp parallel for reduction(+:total_upper) schedule(dynamic, 16)
    for (int i = 0; i < UPPER_ROWS - 1; ++i) {
        double y = (10240 - i) / 8192.0;
        std::size_t base = static_cast<std::size_t>(i) * COLS;
        for (int j = 0; j < COLS; ++j) {
            double x = -2.0 + j / 8192.0;
            int esc = compute_point(x, y);
            if (esc == 0) {
                std::size_t idx = base + static_cast<std::size_t>(j);
                bits[idx >> 6] |= (1ULL << (idx & 63));
            } else {
                total_upper += esc;
            }
        }
    }

    long long axis_total = 0;
    {
        int i = UPPER_ROWS - 1; // 10240
        double y = 0.0;
        std::size_t base = static_cast<std::size_t>(i) * COLS;
        for (int j = 0; j < COLS; ++j) {
            double x = -2.0 + j / 8192.0;
            int esc = compute_point(x, y);
            if (esc == 0) {
                std::size_t idx = base + static_cast<std::size_t>(j);
                bits[idx >> 6] |= (1ULL << (idx & 63));
            } else {
                axis_total += esc;
            }
        }
    }
    long long total_water = 2LL * total_upper + axis_total;

    auto land_at = [&](int i, int j) -> bool {
        int r = (i <= 10240) ? i : (20480 - i);
        std::size_t idx = static_cast<std::size_t>(r) * COLS + static_cast<std::size_t>(j);
        return (bits[idx >> 6] >> (idx & 63)) & 1ULL;
    };

    std::vector<Run> runs;
    runs.reserve(4000000);
    std::vector<int> parent;
    parent.reserve(4000000);

    std::vector<int> prev_ids;
    std::vector<int> cur_ids;

    for (int i = 0; i < ROWS; ++i) {
        cur_ids.clear();
        int j = 0;
        while (j < COLS) {
            if (!land_at(i, j)) {
                ++j;
                continue;
            }
            int l = j;
            while (j < COLS && land_at(i, j)) {
                ++j;
            }
            int r = j - 1;
            int id = static_cast<int>(runs.size());
            runs.push_back(Run{static_cast<std::uint16_t>(l),
                               static_cast<std::uint16_t>(r),
                               static_cast<std::uint16_t>(i)});
            parent.push_back(id);
            cur_ids.push_back(id);
        }
        // Union current runs with previous row runs that overlap.
        std::size_t pi = 0;
        std::size_t ci = 0;
        while (pi < prev_ids.size() && ci < cur_ids.size()) {
            const Run& pr = runs[static_cast<std::size_t>(prev_ids[pi])];
            const Run& cr = runs[static_cast<std::size_t>(cur_ids[ci])];
            if (cr.left <= pr.right && pr.left <= cr.right) {
                unite(parent, prev_ids[pi], cur_ids[ci]);
            }
            if (pr.right < cr.right) {
                ++pi;
            } else {
                ++ci;
            }
        }
        prev_ids.swap(cur_ids);
    }

    std::vector<Agg> agg(runs.size());
    long long land = 0;
    for (std::size_t idx = 0; idx < runs.size(); ++idx) {
        int root = find_root(parent, static_cast<int>(idx));
        std::uint32_t len = static_cast<std::uint32_t>(runs[idx].right - runs[idx].left + 1);
        land += len;
        Agg& a = agg[static_cast<std::size_t>(root)];
        if (!a.seen) {
            a.seen = true;
            a.size = len;
            a.left = runs[idx].left;
            a.right = runs[idx].right;
            a.top = runs[idx].row;
            a.bottom = runs[idx].row;
        } else {
            a.size += len;
            if (runs[idx].left < a.left) a.left = runs[idx].left;
            if (runs[idx].right > a.right) a.right = runs[idx].right;
            if (runs[idx].row < a.top) a.top = runs[idx].row;
            if (runs[idx].row > a.bottom) a.bottom = runs[idx].row;
        }
    }

    std::vector<Agg> comps;
    comps.reserve(agg.size());
    long long islands = 0;
    long long single = 0;
    for (const Agg& a : agg) {
        if (a.seen) {
            ++islands;
            if (a.size == 1) ++single;
            comps.push_back(a);
        }
    }

    std::sort(comps.begin(), comps.end(), [](const Agg& a, const Agg& b) {
        if (a.size != b.size) return a.size > b.size;
        if (a.top != b.top) return a.top < b.top;
        if (a.left != b.left) return a.left < b.left;
        if (a.right != b.right) return a.right < b.right;
        return a.bottom < b.bottom;
    });

    {
        std::ofstream out("islands.csv");
        out << "size,left,right,top,bottom\n";
        std::size_t n = comps.size() < 200 ? comps.size() : 200;
        for (std::size_t k = 0; k < n; ++k) {
            out << comps[k].size << ',' << static_cast<int>(comps[k].left) << ','
                << static_cast<int>(comps[k].right) << ',' << static_cast<int>(comps[k].top)
                << ',' << static_cast<int>(comps[k].bottom) << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"land\": " << land << ", \"islands\": " << islands
            << ", \"single\": " << single << ", \"total\": " << total_water << "}\n";
    }
    return 0;
}
