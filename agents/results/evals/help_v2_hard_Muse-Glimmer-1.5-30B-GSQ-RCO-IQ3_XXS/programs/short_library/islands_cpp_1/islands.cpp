#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>

struct DSU {
    std::vector<int> parent;
    DSU() = default;
    explicit DSU(std::size_t n) : parent(n) {
        for (std::size_t i = 0; i < n; ++i) parent[i] = static_cast<int>(i);
    }
    int find(int x) {
        int r = x;
        while (parent[r] != r) r = parent[r];
        while (parent[x] != r) {
            int nxt = parent[x];
            parent[x] = r;
            x = nxt;
        }
        return r;
    }
    void unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a != b) parent[a] = b;
    }
};

struct Run {
    int left;
    int right;
    int row;
};

struct Island {
    long long size = 0;
    int left = 0;
    int right = 0;
    int top = 0;
    int bottom = 0;
};

int main() {
    const int cols = 20480;
    const int rows = 20481;
    const int halfRows = 10241; // rows 0..10240
    const int axisRow = 10240;

    std::vector<unsigned char> half(static_cast<std::size_t>(halfRows) * static_cast<std::size_t>(cols), 0);

    long long waterHalf = 0;
    long long landHalf = 0;
    long long waterAxis = 0;
    long long landAxis = 0;

#pragma omp parallel for schedule(dynamic, 8) reduction(+ : waterHalf, landHalf, waterAxis, landAxis)
    for (int i = 0; i < halfRows; ++i) {
        const double y = (10240.0 - static_cast<double>(i)) / 8192.0;
        unsigned char* rowPtr = &half[static_cast<std::size_t>(i) * static_cast<std::size_t>(cols)];
        for (int j = 0; j < cols; ++j) {
            const double x = -2.0 + static_cast<double>(j) / 8192.0;
            // Conservative interior tests: only points strictly inside a
            // shrunk cardioid / period-2 bulb are classified as land.
            const double dx = x - 0.25;
            const double q = dx * dx + y * y;
            const bool inCardioid = q * (q + dx) < 0.25 * y * y * (1.0 - 1e-9);
            bool land = false;
            if (!inCardioid) {
                const double bx = x + 1.0;
                if (bx * bx + y * y < (1.0 / 16.0) * (1.0 - 1e-9)) {
                    land = true;
                }
            }
            long long escapeCount = 0;
            if (!land) {
                double re = 0.0;
                double im = 0.0;
                for (int step = 1; step <= 1000; ++step) {
                    const double new_re = re * re - im * im + x;
                    const double new_im = 2.0 * re * im + y;
                    re = new_re;
                    im = new_im;
                    if (re * re + im * im > 4.0) {
                        escapeCount = step;
                        break;
                    }
                }
                land = (escapeCount == 0);
            }
            rowPtr[j] = land ? static_cast<unsigned char>(1) : static_cast<unsigned char>(0);
            if (land) {
                ++landHalf;
                if (i == axisRow) ++landAxis;
            } else {
                waterHalf += escapeCount;
                if (i == axisRow) waterAxis += escapeCount;
            }
        }
    }

    const long long landTotal = 2 * landHalf - landAxis;
    const long long waterTotal = 2 * waterHalf - waterAxis;

    // Row-run union-find over the full (mirrored) grid.
    std::vector<Run> runs;
    runs.reserve(4000000);
    std::vector<int> prevLeft;
    std::vector<int> prevRight;
    std::vector<int> prevId;
    std::vector<int> curLeft;
    std::vector<int> curRight;
    std::vector<int> curId;

    // We need DSU sized by final number of runs; grow dynamically by
    // re-creating with capacity estimate and expanding when needed.
    // Simpler: first pass collects runs without unions? Instead use a
    // DSU that can be extended by appending identity entries.
    std::vector<int> parent;
    auto dsuFind = [&](int x) {
        int r = x;
        while (parent[r] != r) r = parent[r];
        while (parent[x] != r) {
            int nxt = parent[x];
            parent[x] = r;
            x = nxt;
        }
        return r;
    };
    // Lambda recursion for unite needs find; define as std::function-free
    // inline code in loop below.

    for (int i = 0; i < rows; ++i) {
        const int srcRow = (i <= axisRow) ? i : (rows - 1 - i);
        const unsigned char* rowPtr = &half[static_cast<std::size_t>(srcRow) * static_cast<std::size_t>(cols)];
        curLeft.clear();
        curRight.clear();
        curId.clear();
        int j = 0;
        while (j < cols) {
            if (rowPtr[j] == 0) {
                ++j;
                continue;
            }
            const int left = j;
            while (j < cols && rowPtr[j] != 0) ++j;
            const int right = j - 1;
            const int id = static_cast<int>(runs.size());
            runs.push_back(Run{left, right, i});
            parent.push_back(id);
            curLeft.push_back(left);
            curRight.push_back(right);
            curId.push_back(id);
        }
        // Union current runs with overlapping previous-row runs.
        std::size_t p = 0;
        for (std::size_t c = 0; c < curId.size(); ++c) {
            while (p < prevId.size() && prevRight[p] < curLeft[c]) ++p;
            std::size_t q = p;
            while (q < prevId.size() && prevLeft[q] <= curRight[c]) {
                int a = curId[c];
                int b = prevId[q];
                int ra = dsuFind(a);
                int rb = dsuFind(b);
                if (ra != rb) parent[ra] = rb;
                ++q;
            }
        }
        prevLeft.swap(curLeft);
        prevRight.swap(curRight);
        prevId.swap(curId);
    }

    const std::size_t nRuns = runs.size();
    std::vector<long long> aggSize(nRuns, 0);
    std::vector<int> aggLeft(nRuns, cols);
    std::vector<int> aggRight(nRuns, -1);
    std::vector<int> aggTop(nRuns, rows);
    std::vector<int> aggBottom(nRuns, -1);
    std::vector<char> seen(nRuns, 0);

    for (std::size_t idx = 0; idx < nRuns; ++idx) {
        const int root = dsuFind(static_cast<int>(idx));
        const Run& run = runs[idx];
        aggSize[root] += static_cast<long long>(run.right - run.left + 1);
        if (run.left < aggLeft[root]) aggLeft[root] = run.left;
        if (run.right > aggRight[root]) aggRight[root] = run.right;
        if (run.row < aggTop[root]) aggTop[root] = run.row;
        if (run.row > aggBottom[root]) aggBottom[root] = run.row;
        seen[root] = 1;
    }

    std::vector<Island> islands;
    long long singleCount = 0;
    for (std::size_t idx = 0; idx < nRuns; ++idx) {
        if (!seen[idx]) continue;
        Island isl;
        isl.size = aggSize[idx];
        isl.left = aggLeft[idx];
        isl.right = aggRight[idx];
        isl.top = aggTop[idx];
        isl.bottom = aggBottom[idx];
        if (isl.size == 1) ++singleCount;
        islands.push_back(isl);
    }

    std::sort(islands.begin(), islands.end(), [](const Island& a, const Island& b) {
        if (a.size != b.size) return a.size > b.size;
        if (a.top != b.top) return a.top < b.top;
        return a.left < b.left;
    });

    {
        std::ofstream out("islands.csv");
        out << "size,left,right,top,bottom\n";
        const std::size_t take = std::min<std::size_t>(200, islands.size());
        for (std::size_t k = 0; k < take; ++k) {
            out << islands[k].size << ',' << islands[k].left << ',' << islands[k].right << ','
                << islands[k].top << ',' << islands[k].bottom << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"land\": " << landTotal << ", \"islands\": " << islands.size()
            << ", \"single\": " << singleCount << ", \"total\": " << waterTotal << "}\n";
    }
    return 0;
}
