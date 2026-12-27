#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>

struct Run {
    std::uint32_t left;
    std::uint32_t right;
};

struct RowRuns {
    std::vector<Run> runs;
};

static inline int escapeCount(double x, double y) {
    // Sufficient interior tests, with a safety margin so that
    // floating-point rounding cannot make a point outside the
    // test region look inside. Points not accepted here fall
    // back to the exact 1000-step iteration. Returns 0 for land
    // and otherwise the escape step (1..1000).
    {
        const double u = x - 0.25;
        const double q = u * u + y * y;
        if (q * (q + u) < 0.25 * y * y - 1e-12) {
            return 0; // main cardioid
        }
    }
    {
        const double dx = x + 1.0;
        if (dx * dx + y * y < 0.0625 - 1e-12) {
            return 0; // period-2 disk
        }
    }
    double re = 0.0;
    double im = 0.0;
    for (int step = 1; step <= 1000; ++step) {
        const double new_re = re * re - im * im + x;
        const double new_im = 2.0 * re * im + y;
        re = new_re;
        im = new_im;
        if (re * re + im * im > 4.0) {
            return step;
        }
    }
    return 0;
}

static std::uint32_t findRoot(std::vector<std::uint32_t> &parent, std::uint32_t v) {
    std::uint32_t root = v;
    while (parent[root] != root) {
        root = parent[root];
    }
    while (parent[v] != root) {
        const std::uint32_t nxt = parent[v];
        parent[v] = root;
        v = nxt;
    }
    return root;
}

static void unite(std::vector<std::uint32_t> &parent, std::uint32_t a, std::uint32_t b) {
    std::uint32_t ra = findRoot(parent, a);
    std::uint32_t rb = findRoot(parent, b);
    if (ra != rb) {
        // Attach larger index under smaller for determinism.
        if (ra < rb) {
            parent[rb] = ra;
        } else {
            parent[ra] = rb;
        }
    }
}

struct Agg {
    std::uint64_t size = 0;
    std::uint32_t left = 0;
    std::uint32_t right = 0;
    std::uint32_t top = 0;
    std::uint32_t bottom = 0;
    bool seen = false;
};

int main() {
    const std::uint32_t cols = 20480;
    const std::uint32_t rows = 20481;
    const std::uint32_t halfRows = 10241; // rows 0..10240, y >= 0

    std::vector<RowRuns> half(halfRows);
    std::vector<std::uint64_t> rowEscape(halfRows, 0);

#pragma omp parallel for schedule(static)
    for (std::uint32_t i = 0; i < halfRows; ++i) {
        const double y = static_cast<double>(10240 - static_cast<int>(i)) / 8192.0;
        std::vector<std::uint8_t> land(cols);
        double x = -2.0;
        const double stepX = 1.0 / 8192.0;
        std::uint64_t escapeSum = 0;
        for (std::uint32_t j = 0; j < cols; ++j) {
            const int cnt = escapeCount(x, y);
            land[j] = cnt == 0 ? std::uint8_t(1) : std::uint8_t(0);
            if (cnt != 0) {
                escapeSum += static_cast<std::uint64_t>(cnt);
            }
            x += stepX;
        }
        rowEscape[i] = escapeSum;
        RowRuns rr;
        std::uint32_t j = 0;
        while (j < cols) {
            if (land[j]) {
                const std::uint32_t left = j;
                while (j < cols && land[j]) {
                    ++j;
                }
                rr.runs.push_back(Run{left, j - 1});
            } else {
                ++j;
            }
        }
        half[i] = std::move(rr);
    }

    // Build all rows, mirroring rows below the real axis.
    std::vector<RowRuns> all(rows);
    for (std::uint32_t i = 0; i < halfRows; ++i) {
        all[i] = half[i];
    }
    for (std::uint32_t i = halfRows; i < rows; ++i) {
        const std::uint32_t mirror = rows - 1 - i; // 20480 - i
        all[i] = half[mirror];
    }
    half.clear();
    half.shrink_to_fit();

    // Assign run ids row by row.
    std::vector<std::uint32_t> rowStart(rows + 1, 0);
    std::uint32_t totalRuns = 0;
    for (std::uint32_t i = 0; i < rows; ++i) {
        rowStart[i] = totalRuns;
        totalRuns += static_cast<std::uint32_t>(all[i].runs.size());
    }
    rowStart[rows] = totalRuns;

    std::vector<std::uint32_t> parent(totalRuns);
    for (std::uint32_t k = 0; k < totalRuns; ++k) {
        parent[k] = k;
    }

    // Union overlapping runs in consecutive rows.
    for (std::uint32_t i = 0; i + 1 < rows; ++i) {
        const std::vector<Run> &a = all[i].runs;
        const std::vector<Run> &b = all[i + 1].runs;
        std::size_t p = 0;
        std::size_t q = 0;
        while (p < a.size() && q < b.size()) {
            if (a[p].right < b[q].left) {
                ++p;
            } else if (b[q].right < a[p].left) {
                ++q;
            } else {
                // Overlap: at least one common column.
                unite(parent, rowStart[i] + static_cast<std::uint32_t>(p),
                      rowStart[i + 1] + static_cast<std::uint32_t>(q));
                if (a[p].right < b[q].right) {
                    ++p;
                } else {
                    ++q;
                }
            }
        }
    }

    std::vector<Agg> aggs(totalRuns);
    std::uint64_t land = 0;
    for (std::uint32_t i = 0; i < rows; ++i) {
        for (std::uint32_t k = 0; k < static_cast<std::uint32_t>(all[i].runs.size()); ++k) {
            const Run &r = all[i].runs[k];
            const std::uint64_t len = static_cast<std::uint64_t>(r.right) - r.left + 1;
            land += len;
            const std::uint32_t id = rowStart[i] + k;
            const std::uint32_t root = findRoot(parent, id);
            Agg &agg = aggs[root];
            if (!agg.seen) {
                agg.seen = true;
                agg.size = 0;
                agg.left = r.left;
                agg.right = r.right;
                agg.top = i;
                agg.bottom = i;
            }
            agg.size += len;
            if (r.left < agg.left) agg.left = r.left;
            if (r.right > agg.right) agg.right = r.right;
            if (i < agg.top) agg.top = i;
            if (i > agg.bottom) agg.bottom = i;
        }
    }

    std::vector<Agg> comps;
    comps.reserve(totalRuns);
    std::uint64_t single = 0;
    for (const Agg &agg : aggs) {
        if (agg.seen) {
            comps.push_back(agg);
            if (agg.size == 1) {
                ++single;
            }
        }
    }
    const std::uint64_t islands = comps.size();

    std::sort(comps.begin(), comps.end(), [](const Agg &a, const Agg &b) {
        if (a.size != b.size) return a.size > b.size;
        if (a.top != b.top) return a.top < b.top;
        if (a.left != b.left) return a.left < b.left;
        if (a.bottom != b.bottom) return a.bottom < b.bottom;
        return a.right < b.right;
    });

    {
        std::ofstream out("islands.csv");
        out << "size,left,right,top,bottom\n";
        const std::size_t take = std::min<std::size_t>(comps.size(), 200);
        for (std::size_t k = 0; k < take; ++k) {
            out << comps[k].size << ',' << comps[k].left << ',' << comps[k].right
                << ',' << comps[k].top << ',' << comps[k].bottom << '\n';
        }
    }
    {
        // Escape counts are symmetric in y (conjugation), so rows
        // below the real axis have the same escape sums as their
        // mirror rows above it; the real-axis row is counted once.
        std::uint64_t total = 0;
        for (std::uint32_t i = 0; i + 1 < halfRows; ++i) {
            total += 2 * rowEscape[i];
        }
        total += rowEscape[halfRows - 1];
        std::ofstream out("results.json");
        out << "{\"land\": " << land << ", \"islands\": " << islands
            << ", \"single\": " << single << ", \"total\": " << total << "}\n";
    }
    return 0;
}
