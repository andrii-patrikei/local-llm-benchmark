#include <complex>
#include <cmath>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <vector>
#include <algorithm>
#include <string>
#include <cstring>

using ld = long double;
using Cld = std::complex<ld>;

static Cld eval_f(Cld c) {
    Cld z(0, 0);
    for (int i = 0; i < 12; ++i) z = z * z + c;
    return z;
}

// phase difference from a to b, in (-pi, pi]
static ld phase_diff(const Cld &a, const Cld &b) {
    ld na = std::abs(a);
    ld nb = std::abs(b);
    if (na == 0 || nb == 0) return 0;
    Cld u = a / na;
    Cld v = b / nb;
    Cld w = v * std::conj(u);
    return std::atan2(w.imag(), w.real());
}

struct Box {
    ld x0, x1, y0, y1;
};

static bool g_uncertain = false;
static long long g_uncertain_boxes = 0;
static long long g_tiny_boxes = 0;
static long long g_newton_fail = 0;

static void process_segment(Cld p0, Cld p1, Cld f0, Cld f1, int depth, ld &sum) {
    if (std::abs(f0) == 0 || std::abs(f1) == 0) {
        g_uncertain = true;
        return;
    }
    ld d = phase_diff(f0, f1);
    ld ratio = std::abs(f1) / std::abs(f0);
    bool ok = (std::fabsl(d) <= 0.3L && ratio > 0.6L && ratio < 1.67L);
    if (ok || depth >= 30) {
        if (depth >= 30 && !ok) g_uncertain = true;
        sum += d;
        return;
    }
    Cld pm = (p0 + p1) * 0.5L;
    Cld fm = eval_f(pm);
    process_segment(p0, pm, f0, fm, depth + 1, sum);
    process_segment(pm, p1, fm, f1, depth + 1, sum);
}

// Count roots of f inside box. Returns count, or -1 if uncertain.
static int count_roots(const Box &b) {
    g_uncertain = false;
    ld sum = 0;
    const int INIT = 64;
    // bottom edge left->right
    for (int k = 0; k < INIT; ++k) {
        Cld p0(b.x0 + (b.x1 - b.x0) * (ld)k / INIT, b.y0);
        Cld p1(b.x0 + (b.x1 - b.x0) * (ld)(k + 1) / INIT, b.y0);
        process_segment(p0, p1, eval_f(p0), eval_f(p1), 0, sum);
    }
    // right edge bottom->top
    for (int k = 0; k < INIT; ++k) {
        Cld p0(b.x1, b.y0 + (b.y1 - b.y0) * (ld)k / INIT);
        Cld p1(b.x1, b.y0 + (b.y1 - b.y0) * (ld)(k + 1) / INIT);
        process_segment(p0, p1, eval_f(p0), eval_f(p1), 0, sum);
    }
    // top edge right->left
    for (int k = 0; k < INIT; ++k) {
        Cld p0(b.x1 - (b.x1 - b.x0) * (ld)k / INIT, b.y1);
        Cld p1(b.x1 - (b.x1 - b.x0) * (ld)(k + 1) / INIT, b.y1);
        process_segment(p0, p1, eval_f(p0), eval_f(p1), 0, sum);
    }
    // left edge top->bottom
    for (int k = 0; k < INIT; ++k) {
        Cld p0(b.x0, b.y1 - (b.y1 - b.y0) * (ld)k / INIT);
        Cld p1(b.x0, b.y1 - (b.y1 - b.y0) * (ld)(k + 1) / INIT);
        process_segment(p0, p1, eval_f(p0), eval_f(p1), 0, sum);
    }
    if (g_uncertain) return -1;
    ld est = sum / (2.0L * std::acos(-1.0L));
    ld nearest = std::round(est);
    if (std::fabsl(est - nearest) > 0.1L) return -1;
    return (int)nearest;
}

// Newton for P12 (complex), starting from c. Returns true if converged to a root.
static bool newton_p12(Cld &c) {
    for (int iter = 0; iter < 60; ++iter) {
        Cld z(0, 0);
        Cld dz(0, 0);
        for (int i = 0; i < 12; ++i) {
            dz = 2.0L * z * dz + Cld(1, 0);
            z = z * z + c;
            if (std::abs(z) > 1e30L || std::abs(dz) > 1e30L) return false;
        }
        if (std::abs(z) < 1e-18L) return true;
        if (std::abs(dz) == 0) return false;
        Cld step = z / dz;
        c -= step;
        if (std::abs(step) < 1e-15L) return true;
    }
    return false;
}

// Real Newton for real root.
static bool newton_real(ld &x) {
    for (int iter = 0; iter < 60; ++iter) {
        ld z = 0, dz = 0;
        for (int i = 0; i < 12; ++i) {
            dz = 2.0L * z * dz + 1.0L;
            z = z * z + x;
            if (std::fabsl(z) > 1e30L) return false;
        }
        if (std::fabsl(z) < 1e-18L) return true;
        if (dz == 0) return false;
        ld step = z / dz;
        x -= step;
        if (std::fabsl(step) < 1e-15L) return true;
    }
    return false;
}

static bool is_primitive(const Cld &c) {
    Cld z(0, 0);
    for (int n = 1; n <= 11; ++n) {
        z = z * z + c;
        if (std::abs(z) < 1e-12L) return false;
    }
    // z11 computed; check z12 zero already assured by Newton
    return true;
}

int main() {
    std::vector<Box> work;
    work.push_back(Box{-2.0L, 2.0L, -2.0L, 2.0L});
    std::vector<Cld> roots;
    const ld TARGET = 2e-7L;
    while (!work.empty()) {
        Box b = work.back();
        work.pop_back();
        int cnt = count_roots(b);
        if (cnt < 0) ++g_uncertain_boxes;
        if (cnt == 0) continue;
        ld size = b.x1 - b.x0;
        if (cnt == 1 && size <= TARGET) {
            Cld center((b.x0 + b.x1) * 0.5L, (b.y0 + b.y1) * 0.5L);
            Cld cand = center;
            bool ok = newton_p12(cand);
            bool inside = (cand.real() >= b.x0 - size && cand.real() <= b.x1 + size &&
                           cand.imag() >= b.y0 - size && cand.imag() <= b.y1 + size);
            if (!ok || !inside) {
                ++g_newton_fail;

            }
            if (ok && inside) {
                // snap real roots: if imag tiny, refine on real axis
                if (std::fabsl(cand.imag()) < 1e-9L) {
                    ld xr = cand.real();
                    if (newton_real(xr)) cand = Cld(xr, 0.0L);
                }
                roots.push_back(cand);
                continue;
            }
            // fall through to subdivide
        }
        if (size < 1e-8L) {
            ++g_tiny_boxes;
            // last resort: Newton from centre
            Cld center((b.x0 + b.x1) * 0.5L, (b.y0 + b.y1) * 0.5L);
            Cld cand = center;
            if (newton_p12(cand)) roots.push_back(cand);
            continue;
        }
        ld mx = (b.x0 + b.x1) * 0.5L;
        ld my = (b.y0 + b.y1) * 0.5L;
        work.push_back(Box{b.x0, mx, b.y0, my});
        work.push_back(Box{mx, b.x1, b.y0, my});
        work.push_back(Box{b.x0, mx, my, b.y1});
        work.push_back(Box{mx, b.x1, my, b.y1});
    }
    // deduplicate (should not happen, but be safe)
    std::vector<Cld> uniq;
    for (const Cld &r : roots) {
        bool dup = false;
        for (const Cld &q : uniq) {
            if (std::abs(r - q) < 1e-10L) { dup = true; break; }
        }
        if (!dup) uniq.push_back(r);
    }
    // filter primitive period 12
    std::vector<Cld> centres;
    for (Cld r : uniq) {
        if (std::fabsl(r.imag()) < 1e-12L) {
            ld xr = r.real();
            if (newton_real(xr)) r = Cld(xr, 0.0L);
            else r = Cld(r.real(), 0.0L);
        }
        if (is_primitive(r)) centres.push_back(r);
    }
    std::sort(centres.begin(), centres.end(), [](const Cld &a, const Cld &b) {
        if (std::fabsl(a.real() - b.real()) > 1e-15L) return a.real() < b.real();
        return a.imag() < b.imag();
    });
    std::ofstream out("centres.csv");
    out << "x,y\n";
    out << std::fixed << std::setprecision(17);
    long long real_count = 0;
    for (const Cld &r : centres) {
        if (r.imag() == 0.0L) ++real_count;
        out << r.real() << "," << r.imag() << "\n";
    }
    out.close();
    std::ofstream js("results.json");
    js << "{\"centres\": " << centres.size() << ", \"real\": " << real_count << "}\n";
    js.close();
    std::cout << "roots found (all): " << uniq.size() << " centres: " << centres.size() << " real: " << real_count << " uncertain=" << g_uncertain_boxes << " tiny=" << g_tiny_boxes << " newton_fail=" << g_newton_fail << "\n";
    return 0;
}
