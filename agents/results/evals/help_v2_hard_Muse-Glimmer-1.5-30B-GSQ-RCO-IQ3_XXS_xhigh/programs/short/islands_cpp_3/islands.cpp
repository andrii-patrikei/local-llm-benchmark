#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>
#include <algorithm>

static const int W = 20480;
static const int H = 20481;
static const int HALF = 10240;

inline int classify(double x, double y) {
    if (x * x + y * y > 4.0) {
        return 1;
    }
    double u = x - 0.25;
    double q = u * u + y * y;
    double t = 2.0 * q + u + 0.003;
    if (t < 0.0 || q > t * t) {
        return -1;
    }
    double dx = x + 1.0;
    if (dx * dx + y * y < 0.061009) {
        return -1;
    }
    double re = 0.0;
    double im = 0.0;
    for (int iter = 1; iter <= 1000; ++iter) {
        double new_re = re * re - im * im + x;
        double new_im = 2.0 * re * im + y;
        re = new_re;
        im = new_im;
        if (re * re + im * im > 4.0) {
            return iter;
        }
    }
    return -1;
}

struct Run {
    int left;
    int right;
    int row;
};

struct PrevRun {
    int left;
    int right;
    int id;
};

struct Comp {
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
        int nxt = parent[v];
        parent[v] = root;
        v = nxt;
    }
    return root;
}

void unite(std::vector<int> &parent, std::vector<int> &sz, int a, int b) {
    int ra = find_root(parent, a);
    int rb = find_root(parent, b);
    if (ra == rb) {
        return;
    }
    if (sz[ra] < sz[rb]) {
        std::swap(ra, rb);
    }
    parent[rb] = ra;
    sz[ra] += sz[rb];
}

int main() {
    std::vector<std::uint8_t> land(static_cast<std::size_t>(H) * static_cast<std::size_t>(W), 0);
    const double inv8192 = 1.0 / 8192.0;

    long long land_nonaxis = 0;
    long long land_axis = 0;
    long long water_nonaxis = 0;
    long long water_axis = 0;

#pragma omp parallel for schedule(dynamic, 8) reduction(+:land_nonaxis, land_axis, water_nonaxis, water_axis)
    for (int i = 0; i <= HALF; ++i) {
        double y = (HALF - i) * inv8192;
        std::uint8_t *row = &land[static_cast<std::size_t>(i) * static_cast<std::size_t>(W)];
        long long row_land = 0;
        long long row_water = 0;
        for (int j = 0; j < W; ++j) {
            double x = -2.0 + j * inv8192;
            int c = classify(x, y);
            if (c < 0) {
                row[j] = 1;
                ++row_land;
            } else {
                row[j] = 0;
                row_water += c;
            }
        }
        if (i != HALF) {
            int m = H - 1 - i;
            std::uint8_t *mirror = &land[static_cast<std::size_t>(m) * static_cast<std::size_t>(W)];
            for (int j = 0; j < W; ++j) {
                mirror[j] = row[j];
            }
            land_nonaxis += row_land;
            water_nonaxis += row_water;
        } else {
            land_axis += row_land;
            water_axis += row_water;
        }
    }

    long long land_total = 2 * land_nonaxis + land_axis;
    long long total_water = 2 * water_nonaxis + water_axis;

    std::vector<Run> runs;
    runs.reserve(1 << 20);
    std::vector<int> parent;
    std::vector<int> dsz;
    parent.reserve(1 << 20);
    dsz.reserve(1 << 20);
    std::vector<PrevRun> prev;
    std::vector<PrevRun> cur;

    for (int i = 0; i < H; ++i) {
        cur.clear();
        std::uint8_t *row = &land[static_cast<std::size_t>(i) * static_cast<std::size_t>(W)];
        int j = 0;
        while (j < W) {
            if (row[j] != 0) {
                int l = j;
                while (j < W && row[j] != 0) {
                    ++j;
                }
                int r = j - 1;
                int id = static_cast<int>(parent.size());
                parent.push_back(id);
                dsz.push_back(1);
                runs.push_back(Run{l, r, i});
                cur.push_back(PrevRun{l, r, id});
            } else {
                ++j;
            }
        }
        std::size_t idx = 0;
        for (const PrevRun &cr : cur) {
            while (idx < prev.size() && prev[idx].right < cr.left) {
                ++idx;
            }
            for (std::size_t k = idx; k < prev.size() && prev[k].left <= cr.right; ++k) {
                unite(parent, dsz, cr.id, prev[k].id);
            }
        }
        prev.swap(cur);
    }

    int n = static_cast<int>(runs.size());
    std::vector<int> comp_size(static_cast<std::size_t>(n), 0);
    std::vector<int> comp_left(static_cast<std::size_t>(n), std::numeric_limits<int>::max());
    std::vector<int> comp_right(static_cast<std::size_t>(n), 0);
    std::vector<int> comp_top(static_cast<std::size_t>(n), std::numeric_limits<int>::max());
    std::vector<int> comp_bottom(static_cast<std::size_t>(n), 0);
    for (int idx = 0; idx < n; ++idx) {
        int root = find_root(parent, idx);
        const Run &rn = runs[static_cast<std::size_t>(idx)];
        comp_size[static_cast<std::size_t>(root)] += rn.right - rn.left + 1;
        if (rn.left < comp_left[static_cast<std::size_t>(root)]) {
            comp_left[static_cast<std::size_t>(root)] = rn.left;
        }
        if (rn.right > comp_right[static_cast<std::size_t>(root)]) {
            comp_right[static_cast<std::size_t>(root)] = rn.right;
        }
        if (rn.row < comp_top[static_cast<std::size_t>(root)]) {
            comp_top[static_cast<std::size_t>(root)] = rn.row;
        }
        if (rn.row > comp_bottom[static_cast<std::size_t>(root)]) {
            comp_bottom[static_cast<std::size_t>(root)] = rn.row;
        }
    }

    std::vector<Comp> comps;
    comps.reserve(1024);
    long long islands = 0;
    long long single = 0;
    for (int idx = 0; idx < n; ++idx) {
        if (find_root(parent, idx) == idx) {
            ++islands;
            if (comp_size[static_cast<std::size_t>(idx)] == 1) {
                ++single;
            }
            comps.push_back(Comp{comp_size[static_cast<std::size_t>(idx)],
                                  comp_left[static_cast<std::size_t>(idx)],
                                  comp_right[static_cast<std::size_t>(idx)],
                                  comp_top[static_cast<std::size_t>(idx)],
                                  comp_bottom[static_cast<std::size_t>(idx)]});
        }
    }

    std::sort(comps.begin(), comps.end(), [](const Comp &a, const Comp &b) {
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
        std::size_t cnt = comps.size() < 200 ? comps.size() : 200;
        for (std::size_t k = 0; k < cnt; ++k) {
            out << comps[k].size << ',' << comps[k].left << ',' << comps[k].right << ',' << comps[k].top << ',' << comps[k].bottom << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"land\": " << land_total << ", \"islands\": " << islands << ", \"single\": " << single << ", \"total\": " << total_water << "}\n";
    }
    return 0;
}
