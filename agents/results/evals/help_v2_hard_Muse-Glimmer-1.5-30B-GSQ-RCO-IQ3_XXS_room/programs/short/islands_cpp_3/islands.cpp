#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>

#include <omp.h>

namespace {

constexpr int COLS = 20480;
constexpr int ROWS = 20481;
constexpr int TOP_ROWS = 10241;  // rows 0..10240, y >= 0
constexpr int STEPS = 1000;

struct Active {
    double x;
    double y;
    double re;
    double im;
    int col;
};

struct Run {
    int start;
    int end;
    int node;
};

struct NodeInfo {
    int parent;
    long long size;
    int left;
    int right;
    int top;
    int bottom;
};

int find_root(std::vector<NodeInfo> &nodes, int v) {
    int root = v;
    while (nodes[root].parent != root) {
        root = nodes[root].parent;
    }
    while (nodes[v].parent != v) {
        int nxt = nodes[v].parent;
        nodes[v].parent = root;
        v = nxt;
    }
    return root;
}

void merge_nodes(std::vector<NodeInfo> &nodes, int a, int b) {
    int ra = find_root(nodes, a);
    int rb = find_root(nodes, b);
    if (ra == rb) {
        return;
    }
    if (nodes[ra].size < nodes[rb].size) {
        std::swap(ra, rb);
    }
    nodes[rb].parent = ra;
    nodes[ra].size += nodes[rb].size;
    nodes[ra].left = std::min(nodes[ra].left, nodes[rb].left);
    nodes[ra].right = std::max(nodes[ra].right, nodes[rb].right);
    nodes[ra].top = std::min(nodes[ra].top, nodes[rb].top);
    nodes[ra].bottom = std::max(nodes[ra].bottom, nodes[rb].bottom);
}

bool is_land_full(const std::vector<unsigned char> &top_land, int row, int col) {
    int src = row <= 10240 ? row : 20480 - row;
    return top_land[static_cast<std::size_t>(src) * COLS + col] != 0;
}

}  // namespace

int main() {
    std::vector<unsigned char> top_land(static_cast<std::size_t>(TOP_ROWS) * COLS, 0);

    long long water_top = 0;
    long long land_top = 0;

#pragma omp parallel
    {
        std::vector<Active> cur;
        std::vector<Active> nxt;
        cur.reserve(COLS);
        nxt.reserve(COLS);

#pragma omp for reduction(+:water_top, land_top) schedule(dynamic, 4)
        for (int row = 0; row < TOP_ROWS; ++row) {
            const double y = static_cast<double>(10240 - row) / 8192.0;
            unsigned char *row_land = &top_land[static_cast<std::size_t>(row) * COLS];

            cur.clear();
            long long row_land_count = 0;
            for (int col = 0; col < COLS; ++col) {
                const double x = -2.0 + static_cast<double>(col) / 8192.0;

                // Main cardioid: q*(q + x - 1/4) < y^2/4, with a safety margin
                // so that floating-point errors cannot cross the boundary.
                const double q = (x - 0.25) * (x - 0.25) + y * y;
                const double card = q * (q + x - 0.25);
                if (card < 0.25 * y * y - 1e-10) {
                    row_land[col] = 1;
                    ++row_land_count;
                    continue;
                }
                // Period-2 bulb: disk centred at -1 with radius 1/4.
                const double dx = x + 1.0;
                if (dx * dx + y * y < 0.0625 - 1e-10) {
                    row_land[col] = 1;
                    ++row_land_count;
                    continue;
                }
                cur.push_back(Active{x, y, 0.0, 0.0, col});
            }
            land_top += row_land_count;

            long long row_water = 0;
            for (int step = 1; step <= STEPS && !cur.empty(); ++step) {
                nxt.clear();
                for (const Active &p : cur) {
                    const double new_re = p.re * p.re - p.im * p.im + p.x;
                    const double new_im = 2.0 * p.re * p.im + p.y;
                    if (new_re * new_re + new_im * new_im > 4.0) {
                        ++row_water;
                    } else {
                        nxt.push_back(Active{p.x, p.y, new_re, new_im, p.col});
                    }
                }
                cur.swap(nxt);
            }
            // Points still active after 1000 steps are land.
            for (const Active &p : cur) {
                row_land[p.col] = 1;
                ++land_top;
            }
            water_top += row_water;
        }
    }

    // Mirror symmetry: bottom rows repeat the top rows, except the axis row.
    long long middle_land = 0;
    for (int col = 0; col < COLS; ++col) {
        if (top_land[static_cast<std::size_t>(10240) * COLS + col] != 0) {
            ++middle_land;
        }
    }
    const long long land_total = 2 * land_top - middle_land;
    // water_top counts the axis row once and every other top row once; the axis row
    // must count once in the full grid, all others twice.
    const long long middle_water = static_cast<long long>(COLS) - middle_land;
    const long long total_water = 2 * water_top - middle_water;

    // Connected components by runs with union-find.
    std::vector<NodeInfo> nodes;
    nodes.reserve(2000000);
    std::vector<Run> prev_runs;
    std::vector<Run> cur_runs;

    for (int row = 0; row < ROWS; ++row) {
        cur_runs.clear();
        int col = 0;
        while (col < COLS) {
            if (!is_land_full(top_land, row, col)) {
                ++col;
                continue;
            }
            const int start = col;
            while (col < COLS && is_land_full(top_land, row, col)) {
                ++col;
            }
            const int end = col - 1;
            const int node_id = static_cast<int>(nodes.size());
            nodes.push_back(NodeInfo{node_id, static_cast<long long>(end - start + 1), start, end, row, row});
            cur_runs.push_back(Run{start, end, node_id});
        }
        // Merge current runs with overlapping runs of the previous row.
        std::size_t p = 0;
        for (const Run &cr : cur_runs) {
            while (p < prev_runs.size() && prev_runs[p].end < cr.start) {
                ++p;
            }
            for (std::size_t k = p; k < prev_runs.size() && prev_runs[k].start <= cr.end; ++k) {
                merge_nodes(nodes, cr.node, prev_runs[k].node);
            }
        }
        prev_runs.swap(cur_runs);
    }

    struct Island {
        long long size;
        int left;
        int right;
        int top;
        int bottom;
    };
    std::vector<Island> islands;
    islands.reserve(nodes.size());
    for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
        if (nodes[i].parent == i) {
            islands.push_back(Island{nodes[i].size, nodes[i].left, nodes[i].right, nodes[i].top,
                                     nodes[i].bottom});
        }
    }


    long long single = 0;
    for (const Island &is : islands) {
        if (is.size == 1) {
            ++single;
        }
    }

    std::sort(islands.begin(), islands.end(), [](const Island &a, const Island &b) {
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
        const std::size_t limit = std::min<std::size_t>(islands.size(), 200);
        for (std::size_t i = 0; i < limit; ++i) {
            out << islands[i].size << ',' << islands[i].left << ',' << islands[i].right << ','
                << islands[i].top << ',' << islands[i].bottom << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"land\": " << land_total << ", \"islands\": " << islands.size()
            << ", \"single\": " << single << ", \"total\": " << total_water << "}\n";
    }
    return 0;
}
