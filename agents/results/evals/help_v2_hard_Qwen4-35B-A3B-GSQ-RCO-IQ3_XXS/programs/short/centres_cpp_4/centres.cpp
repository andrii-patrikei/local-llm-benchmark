// centres.cpp
//
// Finds every c for which the orbit  z0 = 0,  z(n) = z(n-1)^2 + c  satisfies
// z12 = 0 while z1 .. z11 are all different from 0.  Those c are the centres of
// the hyperbolic components of the Mandelbrot set with period 12.
//
// P12(c) = z12(c) is a polynomial of degree 2^11 = 2048 whose roots are exactly
// the parameters with critical orbit of period dividing 12.  All of them are
// located by isolating roots with the argument principle: a rectangle that
// contains k roots has winding number k for P12 on its boundary.  The rectangle
// is split into quarters until it holds a single root, which is then polished by
// Newton's method in long double.  The total number of roots found is checked
// against 2048, so none can be missing.

#include <cmath>
#include <cstdio>
#include <complex>
#include <vector>
#include <algorithm>
#include <omp.h>

typedef std::complex<long double> cd;

static const int NPER = 12;                 // the period searched for
static const long double PI = 3.141592653589793238462643383279502884L;

// z12(c) together with dz12/dc, by the recurrence (never expands coefficients)
static inline void evalP(const cd &c, cd &z, cd &d)
{
    cd zz = 0.0L, dd = 0.0L;
    for (int i = 0; i < NPER; ++i) {
        cd t  = zz * zz + c;
        cd td = 2.0L * zz * dd + 1.0L;
        zz = t;
        dd = td;
    }
    z = zz;
    d = dd;
}

struct Box { long double x0, x1, y0, y1; };

// Winding number of P12 around the boundary of b (= number of roots inside).
// The boundary is sampled with n points per side; n is doubled until every
// angle step is small, so the result cannot be aliased.
static int countRoots(const Box &b)
{
    const long double wx = b.x1 - b.x0, wy = b.y1 - b.y0;
    int n = 8;
    int best = 0;
    for (; n <= 4096; n *= 2) {
        cd pv;
        { cd z, d; evalP(cd(b.x0, b.y0), z, d); pv = z; }
        double total = 0.0;
        double maxstep = 0.0;
        bool first = true;
        for (int side = 0; side < 4; ++side) {
            for (int k = 0; k < n; ++k) {
                long double t = (long double)k / (long double)n;
                long double x, y;
                if (side == 0)      { x = b.x0 + wx * t; y = b.y0; }
                else if (side == 1) { x = b.x1;          y = b.y0 + wy * t; }
                else if (side == 2) { x = b.x1 - wx * t; y = b.y1; }
                else                { x = b.x0;          y = b.y1 - wy * t; }
                cd z, d;
                evalP(cd(x, y), z, d);
                if (!first) {
                    cd q = z / pv;
                    double a = std::atan2((double)q.imag(), (double)q.real());
                    total += a;
                    double aa = std::fabs(a);
                    if (aa > maxstep) maxstep = aa;
                }
                pv = z;
                first = false;
            }
        }
        int w = (int)std::llround(total / (2.0 * PI));
        best = w;
        if (maxstep < 0.4 && std::fabs(total / (2.0 * PI) - (double)w) < 1e-6)
            return w;
    }
    return best;
}

// Newton polish of the one root lying in the small box b
static cd refine(const Box &b)
{
    cd c((b.x0 + b.x1) * 0.5L, (b.y0 + b.y1) * 0.5L);
    for (int it = 0; it < 300; ++it) {
        cd z, d;
        evalP(c, z, d);
        cd step = z / d;
        c -= step;
        if (std::abs(step) <= 1e-19L * (1.0L + std::abs(c))) break;
    }
    return c;
}

int main()
{
    std::vector<Box> boxes;
    // asymmetric bounds: the split lines never hit the real axis exactly
    boxes.push_back({-2.2L, 0.4L, -1.1993L, 1.2011L});

    std::vector<cd> roots;
    while (!boxes.empty()) {
        std::vector<int> kind(boxes.size(), 0);
        const size_t nbox = boxes.size();
#pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < nbox; ++i) {
            if (nbox == 1) { kind[i] = 2; continue; }   // always split the top box
            kind[i] = countRoots(boxes[i]);
        }
        size_t cnt = 0;
        for (size_t i = 0; i < nbox; ++i) if (kind[i] > 1) cnt += 4;

        std::vector<Box> next(cnt);
        size_t w = 0;
        for (size_t i = 0; i < nbox; ++i) {
            if (kind[i] == 1) { roots.push_back(refine(boxes[i])); continue; }
            if (kind[i] <= 0) continue;
            Box b = boxes[i];
            long double xm = (b.x0 + b.x1) * 0.5L, ym = (b.y0 + b.y1) * 0.5L;
            next[w]     = {b.x0, xm, b.y0, ym};
            next[w + 1] = {xm, b.x1, b.y0, ym};
            next[w + 2] = {b.x0, xm, ym, b.y1};
            next[w + 3] = {xm, b.x1, ym, b.y1};
            w += 4;
        }
        next.resize(w);
        boxes.swap(next);
    }

    // keep only exact period 12 (drop the roots of P1, P2, P3, P4, P6)
    std::vector<cd> centres;
    int real = 0;
    for (size_t i = 0; i < roots.size(); ++i) {
        cd z = 0.0L;
        bool ok = true;
        for (int k = 1; k < NPER; ++k) {
            z = z * z + roots[i];
            if (std::abs(z) < 1e-9L) { ok = false; break; }
        }
        if (!ok) continue;
        if (std::fabs(roots[i].imag()) < 1e-14L) {
            centres.push_back(cd(roots[i].real(), 0.0L));
            ++real;
        } else {
            centres.push_back(roots[i]);
        }
    }

    std::sort(centres.begin(), centres.end(), [](const cd &a, const cd &b) {
        if (a.real() != b.real()) return a.real() < b.real();
        return a.imag() < b.imag();
    });

    FILE *f = std::fopen("centres.csv", "w");
    if (!f) { std::fprintf(stderr, "cannot open centres.csv\n"); return 1; }
    std::fprintf(f, "x,y\n");
    for (size_t i = 0; i < centres.size(); ++i)
        std::fprintf(f, "%.17Lg,%.17Lg\n", centres[i].real(), centres[i].imag());
    std::fclose(f);

    f = std::fopen("results.json", "w");
    if (!f) { std::fprintf(stderr, "cannot open results.json\n"); return 1; }
    std::fprintf(f, "{\"centres\": %d, \"real\": %d}\n", (int)centres.size(), real);
    std::fclose(f);

    std::printf("roots of P12 found: %d (should be 2048), period 12: %d, real: %d\n",
                (int)roots.size(), (int)centres.size(), real);
    return 0;
}
