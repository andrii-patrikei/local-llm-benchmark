// Count the islands of the Mandelbrot set on a 20480 x 20481 grid.
#include <cstdio>
#include <vector>
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <omp.h>

static const int NC = 20480;          // columns
static const int NR = 20481;          // rows
static const int WORDS = NC / 64;     // 320 words per row

static inline int ctz64(uint64_t v) {
    int n = 0;
    if ((v & 0xFFFFFFFFULL) == 0) { n += 32; v >>= 32; }
    if ((v & 0xFFFFULL) == 0) { n += 16; v >>= 16; }
    if ((v & 0xFFULL) == 0) { n += 8; v >>= 8; }
    if ((v & 0xFULL) == 0) { n += 4; v >>= 4; }
    if ((v & 0x3ULL) == 0) { n += 2; v >>= 2; }
    if ((v & 1ULL) == 0) { n += 1; }
    return n;
}

// classify one point: -1 = land, otherwise the step at which it escapes
static inline int classify(double x, double y) {
    double u = x - 0.25;
    double q = u * u + y * y;
    if (q * (q + u) < y * y * 0.25) return -1;   // inside the main cardioid
    double p = x + 1.0;
    if (p * p + y * y < 0.0625) return -1;       // inside the period 2 bulb
    if (x * x + y * y > 4.0) return 1;           // leaves after the first step
    double re = 0.0, im = 0.0, srr = 0.0, sim = 0.0;
    for (int k = 1; k <= 1000; ++k) {
        double nr = srr - sim + x;
        double ni = 2.0 * re * im + y;
        srr = nr * nr;
        sim = ni * ni;
        re = nr;
        im = ni;
        if (srr + sim > 4.0) return k;
    }
    return -1;
}

static void computeRow(int i, uint64_t* rowp, long long& land, long long& water) {
    double y = (10240 - i) / 8192.0;
    long long ll = 0, wl = 0;
    for (int j = 0; j < NC; ++j) {
        double x = -2.0 + j / 8192.0;
        if (classify(x, y) < 0) {
            ++ll;
            rowp[j >> 6] |= 1ULL << (j & 63);
        } else {
            ++wl;
        }
    }
    land += ll;
    water += wl;
}

int main() {
    std::vector<uint64_t> mask((size_t)NR * WORDS, 0ULL);

    long long landHalf = 0, waterHalf = 0;
#pragma omp parallel for reduction(+:landHalf, waterHalf) schedule(static)
    for (int i = 0; i < 10240; ++i) {
        computeRow(i, mask.data() + (size_t)i * WORDS, landHalf, waterHalf);
    }
    long long landAxis = 0, waterAxis = 0;
    computeRow(10240, mask.data() + (size_t)10240 * WORDS, landAxis, waterAxis);

    for (int i = 0; i < 10240; ++i) {
        std::memcpy(mask.data() + (size_t)(20480 - i) * WORDS,
                    mask.data() + (size_t)i * WORDS,
                    WORDS * sizeof(uint64_t));
    }

    const long long land = 2 * landHalf + landAxis;
    const long long waterSum = 2 * waterHalf + waterAxis;

    // ---- connected components over runs of land ----
    std::vector<int> par, rnk;
    std::vector<long long> csize;
    std::vector<int> cleft, cright, ctop, cbot;
    par.reserve(1 << 20);
    rnk.reserve(1 << 20);
    csize.reserve(1 << 20);
    cleft.reserve(1 << 20);
    cright.reserve(1 << 20);
    ctop.reserve(1 << 20);
    cbot.reserve(1 << 20);

    std::vector<int> pStart, pEnd, pId;
    std::vector<int> cStart, cEnd, cId;

    auto emitRun = [&](int start, int end, int row) {
        int id = (int)par.size();
        par.push_back(id);
        rnk.push_back(0);
        csize.push_back((long long)end - start);
        cleft.push_back(start);
        cright.push_back(end - 1);
        ctop.push_back(row);
        cbot.push_back(row);
        cStart.push_back(start);
        cEnd.push_back(end);
        cId.push_back(id);
    };

    std::vector<int> stack;
    auto findRoot = [&](int v) {
        stack.clear();
        while (par[v] != v) { stack.push_back(v); v = par[v]; }
        for (int s : stack) par[s] = v;
        return v;
    };
    auto unite = [&](int a, int b) {
        int ra = findRoot(a), rb = findRoot(b);
        if (ra == rb) return;
        if (rnk[ra] < rnk[rb]) { int t = ra; ra = rb; rb = t; }
        par[rb] = ra;
        if (rnk[ra] == rnk[rb]) ++rnk[ra];
        csize[ra] += csize[rb];
        if (cleft[rb] < cleft[ra]) cleft[ra] = cleft[rb];
        if (cright[rb] > cright[ra]) cright[ra] = cright[rb];
        if (ctop[rb] < ctop[ra]) ctop[ra] = ctop[rb];
        if (cbot[rb] > cbot[ra]) cbot[ra] = cbot[rb];
    };

    for (int i = 0; i < NR; ++i) {
        cStart.clear(); cEnd.clear(); cId.clear();
        const uint64_t* W = mask.data() + (size_t)i * WORDS;
        int open = 0, openStart = 0;
        for (int wi = 0; wi < WORDS; ++wi) {
            uint64_t w = W[wi];
            int base = wi * 64;
            int pos = 0;
            if (open) {
                if (w == ~0ULL) continue;
                int q = ctz64(~w);
                emitRun(openStart, base + q, i);
                open = 0;
                pos = q + 1;
            }
            while (pos < 64) {
                uint64_t r = w >> pos;
                if (r == 0) break;
                int sh = ctz64(r);
                int p = pos + sh;
                uint64_t rr = r >> sh;
                int len = (rr == ~0ULL) ? (64 - p) : ctz64(~rr);
                if (p + len < 64) {
                    emitRun(base + p, base + p + len, i);
                    pos = p + len;
                } else {
                    open = 1;
                    openStart = base + p;
                    break;
                }
            }
        }
        if (open) emitRun(openStart, NC, i);

        int a = 0, b = 0;
        int pn = (int)pId.size();
        int cn = (int)cId.size();
        while (a < pn && b < cn) {
            if (pEnd[a] <= cStart[b]) { ++a; }
            else if (pStart[a] >= cEnd[b]) { ++b; }
            else {
                unite(pId[a], cId[b]);
                if (pEnd[a] < cEnd[b]) ++a; else ++b;
            }
        }
        pStart.swap(cStart);
        pEnd.swap(cEnd);
        pId.swap(cId);
    }

    long long islands = 0, singles = 0;
    std::vector<std::array<long long, 5>> comps;
    comps.reserve(1 << 16);
    for (int id = 0; id < (int)par.size(); ++id) {
        if (findRoot(id) == id) {
            ++islands;
            if (csize[id] == 1) ++singles;
            comps.push_back({csize[id], cleft[id], cright[id], ctop[id], cbot[id]});
        }
    }

    std::sort(comps.begin(), comps.end(), [](const std::array<long long, 5>& a,
                                             const std::array<long long, 5>& b) {
        if (a[0] != b[0]) return a[0] > b[0];
        if (a[3] != b[3]) return a[3] < b[3];
        return a[1] < b[1];
    });

    FILE* f = std::fopen("islands.csv", "w");
    if (!f) { std::fprintf(stderr, "cannot open islands.csv\n"); return 1; }
    std::fprintf(f, "size,left,right,top,bottom\n");
    size_t n = comps.size() < 200 ? comps.size() : 200;
    for (size_t k = 0; k < n; ++k) {
        std::fprintf(f, "%lld,%d,%d,%d,%d\n", comps[k][0], (int)comps[k][1],
                     (int)comps[k][2], (int)comps[k][3], (int)comps[k][4]);
    }
    std::fclose(f);

    f = std::fopen("results.json", "w");
    if (!f) { std::fprintf(stderr, "cannot open results.json\n"); return 1; }
    std::fprintf(f, "{\"land\": %lld, \"islands\": %lld, \"single\": %lld, \"total\": %lld}\n",
                 land, islands, singles, waterSum);
    std::fclose(f);

    std::fprintf(stderr, "runs=%zu islands=%lld land=%lld water=%lld single=%lld "
                         "half_land=%lld half_water=%lld axis_land=%lld axis_water=%lld\n",
                 (size_t)par.size(), islands, land, waterSum, singles,
                 landHalf, waterHalf, landAxis, waterAxis);
    return 0;
}