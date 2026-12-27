// islands.cpp - counts the islands of the Mandelbrot set on a 20480 x 20481 grid.
//
// grid:  column j (0..20479) at x = -2 + j/8192, row i (0..20480) at y = (10240-i)/8192
// orbit: z = 0, then z = z*z + c, count = first step n with |z| > 2 (|z|^2 > 4)
// land  = no escape in steps 1..1000
//
// Steps that are left out are only those whose outcome is known for sure:
//   |c|^2 > 4            -> z after step 1 is c, so it escapes at step 1
//   inside main cardioid -> the orbit is drawn to the attracting fixed point, never escapes
//   inside period 2 bulb -> the orbit is drawn to the attracting 2-cycle, never escapes
// Every other point is iterated step by step in exactly the given order.

#include <cstdio>
#include <cstdint>
#include <climits>
#include <vector>
#include <algorithm>
#include <omp.h>

static const int W = 20480;
static const int H = 20481;
static const int WP = (W + 63) / 64;          // 64-bit words per row

static std::vector<int32_t> par;              // union-find parent over the runs

static int32_t findp(int32_t x) {
    while (par[x] != x) {
        par[x] = par[par[x]];
        x = par[x];
    }
    return x;
}

struct Island {
    long long size;
    int32_t left, right, top, bottom;
};

int main() {
    // ---------- pass 1: land / water ----------
    std::vector<uint64_t> bits((size_t)H * WP, 0ULL);
    unsigned long long land = 0, total = 0;

    #pragma omp parallel for schedule(static) reduction(+:land, total)
    for (int i = 0; i < H; ++i) {
        const double y = (10240.0 - (double)i) * (1.0 / 8192.0);
        const double yy = y * y;
        uint64_t* rb = &bits[(size_t)i * WP];
        for (int j = 0; j < W; ++j) {
            const double x = -2.0 + (double)j * (1.0 / 8192.0);
            const double xx = x * x;
            const double rad = xx + yy;
            if (rad > 4.0) { total += 1ULL; continue; }          // escapes at step 1
            const double u = 1.0 - 4.0 * x;
            const double X = 16.0 * rad - 1.0;
            const double R = 4.0 * (u * u + 16.0 * yy);
            if (X * X <= R - 1e-9) { land++; rb[j >> 6] |= 1ULL << (j & 63); continue; }
            const double dx = x + 1.0;
            if (dx * dx + yy < 0.0625 - 1e-9) { land++; rb[j >> 6] |= 1ULL << (j & 63); continue; }
            double re = 0.0, im = 0.0;
            bool esc = false;
            unsigned cnt = 0;
            for (int n = 1; n <= 1000; ++n) {
                const double nr = re * re - im * im + x;
                const double ni = 2.0 * re * im + y;
                re = nr;
                im = ni;
                if (re * re + im * im > 4.0) { esc = true; cnt = (unsigned)n; break; }
            }
            if (esc) {
                total += cnt;
            } else {
                land++;
                rb[j >> 6] |= 1ULL << (j & 63);
            }
        }
    }

    // ---------- pass 2: horizontal runs of land ----------
    std::vector<int32_t> rowStart(H + 1, 0);
    std::vector<int32_t> rstart, rend, rowOf;
    rstart.reserve(1 << 20);
    rend.reserve(1 << 20);
    rowOf.reserve(1 << 20);
    for (int i = 0; i < H; ++i) {
        const uint64_t* rb = &bits[(size_t)i * WP];
        int j = 0;
        while (j < W) {
            if (((rb[j >> 6] >> (j & 63)) & 1ULL) == 0ULL) {
                j += std::min(W - j, 64 - (j & 63));
                continue;
            }
            const int start = j;
            while (j < W && ((rb[j >> 6] >> (j & 63)) & 1ULL) != 0ULL) ++j;
            rstart.push_back(start);
            rend.push_back(j - 1);
            rowOf.push_back(i);
        }
        rowStart[i + 1] = (int32_t)rstart.size();
    }
    const size_t R = rstart.size();

    // ---------- pass 3: join runs that touch vertically ----------
    par.resize(R);
    std::vector<int32_t> rsize(R, 1);
    for (size_t k = 0; k < R; ++k) par[k] = (int32_t)k;

    for (int i = 1; i < H; ++i) {
        const int32_t p0 = rowStart[i - 1], p1 = rowStart[i];  // runs of row i-1
        const int32_t c0 = rowStart[i], c1 = rowStart[i + 1];  // runs of row i
        int32_t p = p0;
        for (int32_t c = c0; c < c1; ++c) {
            const int32_t cs = rstart[c], ce = rend[c];
            while (p < p1 && rend[p] < cs) ++p;
            while (p < p1 && rstart[p] <= ce) {
                int32_t a = findp(c), b = findp(p);
                if (a != b) {
                    if (rsize[a] < rsize[b]) std::swap(a, b);
                    par[b] = a;
                    rsize[a] += rsize[b];
                }
                ++p;
            }
        }
    }

    // ---------- pass 4: collect the islands ----------
    std::vector<int32_t> first(R, -1), nxt(R, -1);
    for (size_t k = 0; k < R; ++k) {
        int32_t r = findp((int32_t)k);
        nxt[k] = first[r];
        first[r] = (int32_t)k;
    }
    std::vector<Island> isl;
    isl.reserve(1 << 16);
    long long singles = 0;
    for (size_t r = 0; r < R; ++r) {
        if (first[r] < 0) continue;
        long long sz = 0;
        int32_t lo = INT_MAX, hi = INT_MIN, tp = INT_MAX, bt = INT_MIN;
        for (int32_t k = first[r]; k >= 0; k = nxt[k]) {
            sz += (long long)(rend[k] - rstart[k]) + 1LL;
            if (rstart[k] < lo) lo = rstart[k];
            if (rend[k] > hi) hi = rend[k];
            if (rowOf[k] < tp) tp = rowOf[k];
            if (rowOf[k] > bt) bt = rowOf[k];
        }
        if (sz == 1) singles++;
        isl.push_back(Island{sz, lo, hi, tp, bt});
    }

    std::sort(isl.begin(), isl.end(), [](const Island& a, const Island& b) {
        if (a.size != b.size) return a.size > b.size;
        if (a.top != b.top) return a.top < b.top;
        if (a.left != b.left) return a.left < b.left;
        if (a.bottom != b.bottom) return a.bottom < b.bottom;
        return a.right < b.right;
    });

    // ---------- output ----------
    FILE* f = std::fopen("islands.csv", "w");
    if (!f) { std::fprintf(stderr, "cannot open islands.csv\n"); return 1; }
    std::fprintf(f, "size,left,right,top,bottom\n");
    size_t n = std::min<size_t>(isl.size(), 200);
    for (size_t k = 0; k < n; ++k) {
        std::fprintf(f, "%lld,%d,%d,%d,%d\n", isl[k].size, isl[k].left, isl[k].right,
                     isl[k].top, isl[k].bottom);
    }
    std::fclose(f);

    f = std::fopen("results.json", "w");
    if (!f) { std::fprintf(stderr, "cannot open results.json\n"); return 1; }
    std::fprintf(f, "{\"land\": %llu, \"islands\": %zu, \"single\": %lld, \"total\": %llu}\n",
                 land, isl.size(), singles, total);
    std::fclose(f);

    std::fprintf(stderr, "land=%llu islands=%zu single=%lld total=%llu runs=%zu\n",
                 land, isl.size(), singles, total, R);
    return 0;
}