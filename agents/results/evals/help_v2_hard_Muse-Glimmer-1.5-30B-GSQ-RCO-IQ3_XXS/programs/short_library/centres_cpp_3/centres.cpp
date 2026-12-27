#include <complex>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>
#include <algorithm>
#include <omp.h>

using ComplexLD = std::complex<long double>;
const long double PI_L = 3.141592653589793238462643383279502884L;

struct Rect {
    long double x0, y0, x1, y1;
};

struct Root {
    long double x, y;
};

// Evaluate P12(c) = z12 and derivative w12 = dz12/dc.
// z0 = 0, z_{n} = z_{n-1}^2 + c ; w0 = 0, w_n = 2*z_{n-1}*w_{n-1} + 1.
static void eval12(const ComplexLD& c, ComplexLD& p, ComplexLD& w) {
    ComplexLD z(0.0L, 0.0L);
    ComplexLD dw(0.0L, 0.0L);
    for (int n = 0; n < 12; ++n) {
        dw = 2.0L * z * dw + ComplexLD(1.0L, 0.0L);
        z = z * z + c;
    }
    p = z;
    w = dw;
}

// Evaluate z12 only (manual arithmetic, faster than std::complex).
static ComplexLD evalP(const ComplexLD& c) {
    long double zx = 0.0L;
    long double zy = 0.0L;
    for (int n = 0; n < 12; ++n) {
        long double nx = zx * zx - zy * zy + c.real();
        long double ny = 2.0L * zx * zy + c.imag();
        zx = nx;
        zy = ny;
    }
    return ComplexLD(zx, zy);
}

static long double angleDiff(const ComplexLD& a, const ComplexLD& b) {
    long double d = std::arg(b) - std::arg(a);
    while (d > PI_L) d -= 2.0L * PI_L;
    while (d <= -PI_L) d += 2.0L * PI_L;
    return d;
}

// Recursively split a segment of the boundary until the change in
// argument and the change in magnitude are both small.
static void addSegment(const ComplexLD& p0, const ComplexLD& p1,
                       const ComplexLD& v0, const ComplexLD& v1,
                       int depth, long double& sum, bool& bad) {
    if (bad) return;
    if (std::abs(v0) == 0.0L || std::abs(v1) == 0.0L) {
        bad = true;
        return;
    }
    if (depth >= 60) {
        sum += angleDiff(v0, v1);
        return;
    }
    ComplexLD pm = (p0 + p1) * 0.5L;
    ComplexLD vm = evalP(pm);
    if (std::abs(vm) == 0.0L) {
        bad = true;
        return;
    }
    long double d1 = angleDiff(v0, vm);
    long double d2 = angleDiff(vm, v1);
    long double r1 = std::abs(vm) / std::abs(v0);
    long double r2 = std::abs(v1) / std::abs(vm);
    bool ok1 = (std::fabsl(d1) <= 0.1L) && (r1 >= 0.90909090909090909091L) && (r1 <= 1.1L);
    bool ok2 = (std::fabsl(d2) <= 0.1L) && (r2 >= 0.90909090909090909091L) && (r2 <= 1.1L);
    if (ok1 && ok2) {
        sum += d1 + d2;
        return;
    }
    addSegment(p0, pm, v0, vm, depth + 1, sum, bad);
    if (bad) return;
    addSegment(pm, p1, vm, v1, depth + 1, sum, bad);
}

static bool windingNumber(const Rect& r, int& count) {
    long double sum = 0.0L;
    bool bad = false;
    ComplexLD corners[4];
    corners[0] = ComplexLD(r.x0, r.y0);
    corners[1] = ComplexLD(r.x1, r.y0);
    corners[2] = ComplexLD(r.x1, r.y1);
    corners[3] = ComplexLD(r.x0, r.y1);
    ComplexLD vals[4];
    for (int i = 0; i < 4; ++i) {
        vals[i] = evalP(corners[i]);
        if (std::abs(vals[i]) == 0.0L) return false;
    }
    for (int i = 0; i < 4; ++i) {
        int j = (i + 1) % 4;
        addSegment(corners[i], corners[j], vals[i], vals[j], 0, sum, bad);
        if (bad) return false;
    }
    long double nreal = sum / (2.0L * PI_L);
    long double nearest = std::round(nreal);
    if (std::fabsl(nreal - nearest) > 0.05L) return false;
    count = static_cast<int>(nearest);
    return true;
}

// Newton iteration for P12(c)=0 starting from c0.
// Returns true and sets out if it converges to any root (exact period
// is checked separately by the caller).
static bool newton(const ComplexLD& c0, ComplexLD& out) {
    ComplexLD c = c0;
    for (int iter = 0; iter < 60; ++iter) {
        ComplexLD p, w;
        eval12(c, p, w);
        if (std::abs(w) == 0.0L) return false;
        ComplexLD step = p / w;
        c -= step;
        if (std::abs(step) < 1.0e-18L) break;
        if (iter == 59) return false;
    }
    ComplexLD p, w;
    eval12(c, p, w);
    if (std::abs(p) > 1.0e-10L) return false;
    out = c;
    return true;
}

static bool isExactPeriod12(const ComplexLD& c) {
    ComplexLD z(0.0L, 0.0L);
    for (int n = 1; n <= 11; ++n) {
        z = z * z + c;
        if (std::abs(z) < 1.0e-9L) return false;
    }
    return true;
}

static bool rootNear(const std::vector<Root>& v, const Root& r) {
    for (const Root& q : v) {
        long double dx = q.x - r.x;
        long double dy = q.y - r.y;
        if (dx * dx + dy * dy < 1.0e-18L) return true; // distance < 1e-9
    }
    return false;
}

static void pushChildren(std::vector<Rect>& stack, const Rect& r) {
    long double xm = (r.x0 + r.x1) * 0.5L;
    long double ym = (r.y0 + r.y1) * 0.5L;
    stack.push_back(Rect{r.x0, r.y0, xm, ym});
    stack.push_back(Rect{xm, r.y0, r.x1, ym});
    stack.push_back(Rect{r.x0, ym, xm, r.y1});
    stack.push_back(Rect{xm, ym, r.x1, r.y1});
}

static void processRect(const Rect& initial, std::vector<Root>& roots) {
    std::vector<Rect> stack;
    stack.push_back(initial);
    while (!stack.empty()) {
        Rect r = stack.back();
        stack.pop_back();
        long double width = r.x1 - r.x0;
        int count = 0;
        bool reliable = windingNumber(r, count);
        if (!reliable) {
            if (width > 1.0e-12L) {
                pushChildren(stack, r);
            }
            continue;
        }
        if (count == 0) continue;
        if (count == 1 && width <= 1.0e-7L) {
            ComplexLD centre((r.x0 + r.x1) * 0.5L, (r.y0 + r.y1) * 0.5L);
            ComplexLD out;
            if (newton(centre, out)) {
                // Converged to a root of P12; discard it if it is a
                // lower-period centre, otherwise record it.
                if (isExactPeriod12(out)) {
                    Root cand{out.real(), out.imag()};
                    if (std::fabsl(cand.y) < 1.0e-12L) cand.y = 0.0L;
                    if (!rootNear(roots, cand)) roots.push_back(cand);
                }
            } else if (width > 1.0e-13L) {
                pushChildren(stack, r);
            }
            continue;
        }
        if (count > 1 && width <= 1.0e-9L) {
            // Try a few starting points; if we recover exactly `count`
            // distinct roots, accept them, otherwise split further.
            std::vector<Root> found;
            for (int ix = 0; ix < 3; ++ix) {
                for (int iy = 0; iy < 3; ++iy) {
                    ComplexLD start(r.x0 + width * (0.25L + 0.25L * static_cast<long double>(ix)),
                                    r.y0 + width * (0.25L + 0.25L * static_cast<long double>(iy)));
                    ComplexLD out;
                    if (newton(start, out) && isExactPeriod12(out)) {
                        Root cand{out.real(), out.imag()};
                        if (std::fabsl(cand.y) < 1.0e-12L) cand.y = 0.0L;
                        if (!rootNear(found, cand)) found.push_back(cand);
                    }
                }
            }
            if (static_cast<int>(found.size()) == count) {
                for (const Root& cand : found) {
                    if (!rootNear(roots, cand)) roots.push_back(cand);
                }
                continue;
            }
            if (width > 1.0e-12L) {
                pushChildren(stack, r);
            }
            continue;
        }
        // Split: either count > 1, or count == 1 but rectangle too large.
        if (width > 1.0e-13L) pushChildren(stack, r);
    }
}

int main() {
    // Initial box covering the disc |c| <= 2 (all centres lie there),
    // with asymmetric offsets so subdivision lines avoid hitting
    // roots lying on the real axis exactly.
    Rect whole{-2.17L, -1.89L, 2.13L, 2.11L};
    std::vector<Rect> initials;
    const int nx = 4;
    const int ny = 4;
    for (int ix = 0; ix < nx; ++ix) {
        for (int iy = 0; iy < ny; ++iy) {
            long double x0 = whole.x0 + (whole.x1 - whole.x0) * static_cast<long double>(ix) / static_cast<long double>(nx);
            long double x1 = whole.x0 + (whole.x1 - whole.x0) * static_cast<long double>(ix + 1) / static_cast<long double>(nx);
            long double y0 = whole.y0 + (whole.y1 - whole.y0) * static_cast<long double>(iy) / static_cast<long double>(ny);
            long double y1 = whole.y0 + (whole.y1 - whole.y0) * static_cast<long double>(iy + 1) / static_cast<long double>(ny);
            initials.push_back(Rect{x0, y0, x1, y1});
        }
    }
    std::vector<Root> all;
    std::vector<std::vector<Root>> perThread(initials.size());
#pragma omp parallel
    {
#pragma omp for schedule(dynamic)
        for (std::size_t i = 0; i < initials.size(); ++i) {
            processRect(initials[i], perThread[i]);
        }
    }
    for (const std::vector<Root>& v : perThread) {
        for (const Root& r : v) {
            if (!rootNear(all, r)) all.push_back(r);
        }
    }
    std::sort(all.begin(), all.end(), [](const Root& a, const Root& b) {
        if (a.x != b.x) return a.x < b.x;
        return a.y < b.y;
    });
    long long realCount = 0;
    for (const Root& r : all) {
        if (r.y == 0.0L) ++realCount;
    }
    {
        std::ofstream out("centres.csv");
        out << "x,y\n";
        out << std::fixed << std::setprecision(17);
        for (const Root& r : all) {
            out << r.x << ',' << r.y << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"centres\": " << all.size() << ", \"real\": " << realCount << "}\n";
    }
    return 0;
}
