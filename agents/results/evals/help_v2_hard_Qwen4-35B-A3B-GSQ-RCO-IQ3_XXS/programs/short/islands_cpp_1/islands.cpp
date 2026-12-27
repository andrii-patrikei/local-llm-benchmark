// islands.cpp -- count islands of the Mandelbrot set on a 20480 x 20481 grid.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>
#include <omp.h>

static const int COLS = 20480;          // columns 0..20479, x = -2 + j/8192
static const int ROWS = 20481;          // rows 0..20480, y = (10240 - i)/8192
static const int WORDS = COLS / 64;     // 320 words per row bitmap
static const int HALF = 10240;          // rows 0..10240 computed, rest mirrored
static const int MAXIT = 1000;

struct Run { int row, left, right; };

// Returns the escape step of the point (1..1000) for water, or 0 if the point
// is land (never escapes within the 1000 steps).
static inline long long waterCount(const double x, const double y) {
    if (x * x + y * y > 4.0) return 1;
    double q = (x - 0.25) * (x - 0.25) + y * y;
    if (q * (q + x - 0.25) < y * y * 0.25 - 1e-9) return 0; // land
    double dx = x + 1.0;
    if (dx * dx + y * y < 0.0625 - 1e-9) return 0;           // land
    double re = 0.0, im = 0.0;
    for (int k = 1; k <= MAXIT; ++k) {
        double nr = re * re - im * im + x;
        double ni = 2.0 * re * im + y;
        re = nr;
        im = ni;
        if (re * re + im * im > 4.0) return k;
    }
    return 0; // land
}

int main() {
    // x per column (exact in double)
    std::vector<double> xs(COLS);
    for (int j = 0; j < COLS; ++j) xs[j] = -2.0 + (double)j / 8192.0;

    // land bitmap: 320 words per row
    std::vector<uint64_t> bitmap((size_t)ROWS * WORDS, 0);
    std::vector<long long> rowSum(HALF + 1, 0);

    #pragma omp parallel
    {
        std::vector<long long> local(HALF + 1, 0);
        #pragma omp for schedule(static)
        for (int i = 0; i <= HALF; ++i) {
            double y = (double)(10240 - i) / 8192.0;
            uint64_t* words = &bitmap[(size_t)i * WORDS];
            long long sum = 0;
            for (int j = 0; j < COLS; ++j) {
                long long k = waterCount(xs[j], y);
                if (k == 0) {
                    words[j >> 6] |= (uint64_t)1 << (j & 63);
                } else {
                    sum += k;
                }
            }
            local[i] = sum;
        }
        #pragma omp critical
        {
            for (int i = 0; i <= HALF; ++i) rowSum[i] += local[i];
        }
    }

    // mirror lower half: rows 10241..20480 mirror rows 10239..0 (bit-identical orbits)
    #pragma omp parallel for schedule(static)
    for (int i = HALF + 1; i < ROWS; ++i) {
        const uint64_t* src = &bitmap[(size_t)(2 * HALF - i) * WORDS];
        uint64_t* dst = &bitmap[(size_t)i * WORDS];
        for (int w = 0; w < WORDS; ++w) dst[w] = src[w];
    }

    long long land = 0;
    for (size_t w = 0; w < bitmap.size(); ++w) land += __builtin_popcountll(bitmap[w]);

    long long total = rowSum[HALF];
    for (int i = 0; i < HALF; ++i) total += 2 * rowSum[i];

    // extract horizontal runs of land
    std::vector<Run> runs;
    runs.reserve(1 << 20);
    for (int i = 0; i < ROWS; ++i) {
        const uint64_t* words = &bitmap[(size_t)i * WORDS];
        int runStart = -1, prevCol = -1;
        for (int w = 0; w < WORDS; ++w) {
            uint64_t word = words[w];
            while (word) {
                int b = __builtin_ctzll(word);
                int col = (w << 6) + b;
                if (runStart >= 0 && col == prevCol + 1) {
                    // extend current run
                } else {
                    if (runStart >= 0) runs.push_back({i, runStart, prevCol});
                    runStart = col;
                }
                prevCol = col;
                word &= word - 1;
            }
        }
        if (runStart >= 0) runs.push_back({i, runStart, prevCol});
    }

    // union-find over runs (overlap between consecutive rows)
    const int R = (int)runs.size();
    std::vector<int> parent(R);
    for (int i = 0; i < R; ++i) parent[i] = i;
    std::vector<int> rank_(R, 0);

    // find runs that start in each row
    std::vector<int> rowStart(ROWS + 1, -1);
    for (int k = 0; k < R; ++k) {
        int r = runs[k].row;
        if (rowStart[r] < 0) rowStart[r] = k;
    }

    // two-pointer merge between consecutive rows
    for (int i = 0; i + 1 < ROWS; ++i) {
        int a = rowStart[i], b = rowStart[i + 1];
        if (a < 0 || b < 0) continue;
        int ea = a, eb = b;
        while (ea < R && runs[ea].row == i && eb < R && runs[eb].row == i + 1) {
            if (runs[ea].left <= runs[eb].right && runs[eb].left <= runs[ea].right) {
                // union
                int ra = ea, rb = eb;
                while (parent[ra] != ra) ra = parent[ra];
                while (parent[rb] != rb) rb = parent[rb];
                if (ra != rb) {
                    if (rank_[ra] < rank_[rb]) std::swap(ra, rb);
                    parent[rb] = ra;
                    if (rank_[ra] == rank_[rb]) ++rank_[ra];
                }
            }
            if (runs[ea].right < runs[eb].right) ++ea; else ++eb;
        }
    }

    // component statistics
    std::vector<long long> csize(R, 0);
    std::vector<int> ctop(R, 0), cbot(R, 0), cleft(R, 0), cright(R, 0);
    for (int k = 0; k < R; ++k) {
        int root = k;
        while (parent[root] != root) root = parent[parent[root]];
        if (csize[root] == 0) {
            ctop[root] = cbot[root] = runs[k].row;
            cleft[root] = runs[k].left;
            cright[root] = runs[k].right;
        } else {
            cleft[root] = std::min(cleft[root], runs[k].left);
            cright[root] = std::max(cright[root], runs[k].right);
            ctop[root] = std::min(ctop[root], runs[k].row);
            cbot[root] = std::max(cbot[root], runs[k].row);
        }
        csize[root] += runs[k].right - runs[k].left + 1;
    }

    struct Comp { long long size; int top, left, right, bottom; };
    std::vector<Comp> comps;
    comps.reserve(R);
    for (int k = 0; k < R; ++k) {
        int root = k;
        while (parent[root] != root) root = parent[parent[root]];
        if (root == k) comps.push_back({csize[k], ctop[k], cleft[k], cright[k], cbot[k]});
    }

    std::sort(comps.begin(), comps.end(), [](const Comp& a, const Comp& b) {
        if (a.size != b.size) return a.size > b.size;
        if (a.top != b.top) return a.top < b.top;
        if (a.left != b.left) return a.left < b.left;
        if (a.right != b.right) return a.right < b.right;
        return a.bottom < b.bottom;
    });

    long long single = 0;
    for (const Comp& c : comps) if (c.size == 1) ++single;

    {
        std::ofstream f("islands.csv");
        f << "size,left,right,top,bottom\n";
        int n = (int)std::min((size_t)200, comps.size());
        for (int i = 0; i < n; ++i) {
            f << comps[i].size << ',' << comps[i].left << ',' << comps[i].right
              << ',' << comps[i].top << ',' << comps[i].bottom << '\n';
        }
    }
    {
        std::ofstream f("results.json");
        f << "{\"land\": " << land << ", \"islands\": " << (long long)comps.size()
          << ", \"single\": " << single << ", \"total\": " << total << "}\n";
    }
    std::printf("land=%lld islands=%zu single=%lld total=%lld\n", land, comps.size(), single, total);
    return 0;
}