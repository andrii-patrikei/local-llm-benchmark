#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <vector>

struct DSU {
    std::vector<int> parent;
    std::vector<int> comp_size;
    std::vector<int> left;
    std::vector<int> right;
    std::vector<int> top;
    std::vector<int> bottom;

    int find_root(int v) {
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

    void unite(int a, int b) {
        a = find_root(a);
        b = find_root(b);
        if (a == b) {
            return;
        }
        if (comp_size[a] < comp_size[b]) {
            std::swap(a, b);
        }
        parent[b] = a;
        comp_size[a] += comp_size[b];
    }

    int add_run(int l, int r, int row) {
        int id = static_cast<int>(parent.size());
        parent.push_back(id);
        comp_size.push_back(1);
        left.push_back(l);
        right.push_back(r);
        top.push_back(row);
        bottom.push_back(row);
        return id;
    }
};

struct PrevRun {
    int l;
    int r;
    int id;
};

struct Agg {
    long long size = 0;
    int left = std::numeric_limits<int>::max();
    int right = -1;
    int top = std::numeric_limits<int>::max();
    int bottom = -1;
};

int main() {
    const int kCols = 20480;
    const int kTopRows = 10241;
    const int kAxisRow = 10240;
    const int kMaxIter = 1000;

    std::vector<double> xs(kCols);
    std::vector<double> ys(kTopRows);
    for (int j = 0; j < kCols; ++j) {
        xs[j] = -2.0 + static_cast<double>(j) / 8192.0;
    }
    for (int i = 0; i < kTopRows; ++i) {
        ys[i] = (10240.0 - static_cast<double>(i)) / 8192.0;
    }

    std::vector<std::uint8_t> land(static_cast<std::size_t>(kTopRows) * static_cast<std::size_t>(kCols), 0);

    long long total_top = 0;
    long long axis_total = 0;

#pragma omp parallel reduction(+:total_top, axis_total)
    {
#pragma omp for schedule(dynamic, 16)
        for (int i = 0; i < kTopRows; ++i) {
            const double y = ys[i];
            const double y2 = y * y;
            std::uint8_t* row = &land[static_cast<std::size_t>(i) * static_cast<std::size_t>(kCols)];
            for (int j = 0; j < kCols; ++j) {
                const double x = xs[j];
                const double x2 = x * x;
                if (x2 + y2 > 4.0) {
                    ++total_top;
                    if (i == kAxisRow) {
                        ++axis_total;
                    }
                    continue;
                }
                // Main cardioid interior test. In exact arithmetic
                // L*L < 4*A is equivalent to the attracting fixed point
                // condition when L >= 0, and implies it when L < 0.
                // The 1e-9 margin makes the floating-point test safe:
                // points that are not safely inside fall through to
                // the full iteration.
                const double a = 1.0 - 4.0 * x;
                const double b = -4.0 * y;
                const double A = a * a + b * b;
                const double L = A - 2.0 * a;
                if (L * L < 4.0 * A - 1e-9) {
                    row[j] = 1;
                    continue;
                }
                // Period-2 bulb: the disk |c + 1| < 1/4, with a
                // small safety margin.
                const double dx = x + 1.0;
                if (dx * dx + y2 < 0.0625 - 1e-9) {
                    row[j] = 1;
                    continue;
                }
                // First step from 0 gives z = c (count 1, already
                // checked for escape above). Iterate from there.
                double re = x;
                double im = y;
                int cnt = 1;
                bool escaped = false;
                for (int k = 2; k <= kMaxIter; ++k) {
                    const double new_re = re * re - im * im + x;
                    const double new_im = 2.0 * re * im + y;
                    re = new_re;
                    im = new_im;
                    cnt = k;
                    if (re * re + im * im > 4.0) {
                        escaped = true;
                        break;
                    }
                }
                if (escaped) {
                    total_top += cnt;
                    if (i == kAxisRow) {
                        axis_total += cnt;
                    }
                } else {
                    row[j] = 1;
                }
            }
        }
    }

    const long long total_full = 2 * total_top - axis_total;

    DSU dsu;
    std::vector<PrevRun> prev;
    std::vector<PrevRun> cur;
    prev.reserve(1024);
    cur.reserve(1024);

    for (int i = 0; i <= 20480; ++i) {
        const int src = (i <= kAxisRow) ? i : 20480 - i;
        const std::uint8_t* row = &land[static_cast<std::size_t>(src) * static_cast<std::size_t>(kCols)];
        cur.clear();
        int j = 0;
        while (j < kCols) {
            if (row[j] == 0) {
                ++j;
                continue;
            }
            const int l = j;
            while (j < kCols && row[j] != 0) {
                ++j;
            }
            const int r = j - 1;
            const int id = dsu.add_run(l, r, i);
            for (const PrevRun& pr : prev) {
                if (pr.r < l) {
                    continue;
                }
                if (pr.l > r) {
                    break;
                }
                dsu.unite(id, pr.id);
            }
            cur.push_back(PrevRun{l, r, id});
        }
        prev.swap(cur);
    }

    std::vector<Agg> agg(dsu.parent.size());
    for (int id = 0; id < static_cast<int>(dsu.parent.size()); ++id) {
        const int root = dsu.find_root(id);
        Agg& a = agg[root];
        a.size += static_cast<long long>(dsu.right[id]) - dsu.left[id] + 1;
        a.left = std::min(a.left, dsu.left[id]);
        a.right = std::max(a.right, dsu.right[id]);
        a.top = std::min(a.top, dsu.top[id]);
        a.bottom = std::max(a.bottom, dsu.bottom[id]);
    }

    std::vector<Agg> components;
    long long land_total = 0;
    long long single = 0;
    for (const Agg& a : agg) {
        if (a.size == 0) {
            continue;
        }
        components.push_back(a);
        land_total += a.size;
        if (a.size == 1) {
            ++single;
        }
    }

    std::sort(components.begin(), components.end(), [](const Agg& A, const Agg& B) {
        if (A.size != B.size) {
            return A.size > B.size;
        }
        if (A.top != B.top) {
            return A.top < B.top;
        }
        return A.left < B.left;
    });

    {
        std::ofstream out("islands.csv");
        out << "size,left,right,top,bottom\n";
        const std::size_t take = std::min<std::size_t>(200, components.size());
        for (std::size_t k = 0; k < take; ++k) {
            out << components[k].size << ',' << components[k].left << ','
                << components[k].right << ',' << components[k].top << ','
                << components[k].bottom << '\n';
        }
    }

    {
        std::ofstream out("results.json");
        out << "{\"land\": " << land_total << ", \"islands\": "
            << components.size() << ", \"single\": " << single
            << ", \"total\": " << total_full << "}\n";
    }

    return 0;
}
