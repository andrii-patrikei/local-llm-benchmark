#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <vector>

#ifndef PERIOD
#define PERIOD 12
#endif

using cd = std::complex<double>;
using cld = std::complex<long double>;

// ---------- scaled complex arithmetic for f and f' ----------
struct Scaled {
    double re = 0.0;
    double im = 0.0;
    int exp = 0; // value = (re + i im) * 2^exp, max(|re|,|im|) in [0.5,1) unless zero
};

static Scaled normalize_scaled(double re, double im, int exp) {
    if (re == 0.0 && im == 0.0) {
        return Scaled{0.0, 0.0, 0};
    }
    double m = std::max(std::fabs(re), std::fabs(im));
    int k = 0;
    std::frexp(m, &k); // m = frac * 2^k, frac in [0.5,1)
    re = std::ldexp(re, -k);
    im = std::ldexp(im, -k);
    exp += k;
    return Scaled{re, im, exp};
}

static Scaled add_scaled(const Scaled& a, const Scaled& b) {
    if (a.re == 0.0 && a.im == 0.0) return b;
    if (b.re == 0.0 && b.im == 0.0) return a;
    if (a.exp > b.exp) {
        int shift = a.exp - b.exp;
        if (shift >= 60) return a;
        double bre = std::ldexp(b.re, -shift);
        double bim = std::ldexp(b.im, -shift);
        return normalize_scaled(a.re + bre, a.im + bim, a.exp);
    }
    if (b.exp > a.exp) {
        int shift = b.exp - a.exp;
        if (shift >= 60) return b;
        double are = std::ldexp(a.re, -shift);
        double aim = std::ldexp(a.im, -shift);
        return normalize_scaled(are + b.re, aim + b.im, b.exp);
    }
    return normalize_scaled(a.re + b.re, a.im + b.im, a.exp);
}

static Scaled square_scaled(const Scaled& a) {
    if (a.re == 0.0 && a.im == 0.0) return Scaled{0.0, 0.0, 0};
    double re = a.re * a.re - a.im * a.im;
    double im = 2.0 * a.re * a.im;
    return normalize_scaled(re, im, 2 * a.exp);
}

// Evaluate g = f'/f at c. Return false if f == 0 or ratio too large.
static bool eval_g(const cd& c, cd& g_out) {
    Scaled z{0.0, 0.0, 0};
    Scaled d{0.0, 0.0, 0};
    Scaled cc = normalize_scaled(c.real(), c.imag(), 0);
    Scaled one{1.0, 0.0, 0};
    for (int i = 0; i < PERIOD; ++i) {
        // d_new = 2*z*d + 1  (using old z,d)
        double pre = z.re * d.re - z.im * d.im;
        double pim = z.re * d.im + z.im * d.re;
        Scaled prod = normalize_scaled(2.0 * pre, 2.0 * pim, z.exp + d.exp);
        Scaled d_new = add_scaled(prod, one);
        Scaled z_new = add_scaled(square_scaled(z), cc);
        z = z_new;
        d = d_new;
    }
    if (z.re == 0.0 && z.im == 0.0) return false;
    double denom = z.re * z.re + z.im * z.im;
    double gre = (d.re * z.re + d.im * z.im) / denom;
    double gim = (d.im * z.re - d.re * z.im) / denom;
    int ediff = d.exp - z.exp;
    if (ediff > 80 || ediff < -80) return false;
    g_out = cd(std::ldexp(gre, ediff), std::ldexp(gim, ediff));
    return true;
}

// ---------- adaptive Simpson for one subsegment (parameter s in [0,1]) ----------
static const int MAX_DEPTH = 30;
static const int INITIAL_K = 8;

static cd adaptive_simpson(double l, double r, const cd& gl, const cd& gm, const cd& gr,
                           const cd& S, int depth, double tol,
                           const cd& a, const cd& dvec, bool& ok) {
    if (!ok) return cd(0.0, 0.0);
    double m = 0.5 * (l + r);
    double m1 = 0.5 * (l + m);
    double m2 = 0.5 * (m + r);
    cd g_m1, g_m2;
    if (!eval_g(a + m1 * dvec, g_m1) || !eval_g(a + m2 * dvec, g_m2)) {
        ok = false;
        return cd(0.0, 0.0);
    }
    cd S_left = ((m - l) / 6.0) * (gl + 4.0 * g_m1 + gm);
    cd S_right = ((r - m) / 6.0) * (gm + 4.0 * g_m2 + gr);
    cd err = S_left + S_right - S;
    if (depth >= MAX_DEPTH || std::abs(err) <= 15.0 * tol) {
        if (depth >= MAX_DEPTH && std::abs(err) > 15.0 * tol) {
            // still accept as best effort; caller checks real part / rounding
        }
        return S_left + S_right + err / 15.0;
    }
    cd left = adaptive_simpson(l, m, gl, g_m1, gm, S_left, depth + 1, tol * 0.5, a, dvec, ok);
    if (!ok) return cd(0.0, 0.0);
    cd right = adaptive_simpson(m, r, gm, g_m2, gr, S_right, depth + 1, tol * 0.5, a, dvec, ok);
    return left + right;
}

static bool integral_subsegment(const cd& a, const cd& b, double tol, cd& out) {
    cd dvec = b - a;
    cd gl, gm, gr;
    if (!eval_g(a, gl) || !eval_g(a + 0.5 * dvec, gm) || !eval_g(b, gr)) return false;
    cd S = (1.0 / 6.0) * (gl + 4.0 * gm + gr);
    bool ok = true;
    out = adaptive_simpson(0.0, 1.0, gl, gm, gr, S, 0, tol, a, dvec, ok);
    return ok;
}

// Integral of g along straight segment a -> b (counterclockwise edge).
static bool integral_edge(const cd& a, const cd& b, cd& out) {
    cd dvec = b - a;
    double len = std::abs(dvec);
    if (len == 0.0) {
        out = cd(0.0, 0.0);
        return true;
    }
    double tol_I = 0.01; // absolute tolerance for this edge integral
    double tol_t = tol_I / len; // tolerance for integral over t in [0,1] (whole edge)
    // Split into INITIAL_K subsegments; each subsegment tolerance (in its own s) = tol_t
    cd total_t = cd(0.0, 0.0);
    for (int i = 0; i < INITIAL_K; ++i) {
        cd ai = a + dvec * (static_cast<double>(i) / static_cast<double>(INITIAL_K));
        cd bi = a + dvec * (static_cast<double>(i + 1) / static_cast<double>(INITIAL_K));
        cd sub;
        if (!integral_subsegment(ai, bi, tol_t, sub)) return false;
        total_t += sub / static_cast<double>(INITIAL_K);
    }
    out = dvec * total_t;
    return true;
}

// Count roots in rectangle (CCW). Return -1 if uncertain.
static int count_rect(double xlo, double xhi, double ylo, double yhi) {
    cd corners[4] = {cd(xlo, ylo), cd(xhi, ylo), cd(xhi, yhi), cd(xlo, yhi)};
    cd total(0.0, 0.0);
    for (int i = 0; i < 4; ++i) {
        cd seg;
        if (!integral_edge(corners[i], corners[(i + 1) % 4], seg)) return -1;
        total += seg;
    }
    double est = total.imag() / (2.0 * std::acos(-1.0));
    long long nearest = std::llround(est);
    if (std::fabs(est - static_cast<double>(nearest)) > 0.1) return -1;
    if (std::fabs(total.real()) > 0.2) return -1;
    if (nearest < 0) return -1;
    return static_cast<int>(nearest);
}

// ---------- Newton in long double ----------
static bool eval_fd_ld(const cld& c, cld& z_out, cld& d_out) {
    cld z(0.0L, 0.0L);
    cld d(0.0L, 0.0L);
    for (int i = 0; i < PERIOD; ++i) {
        d = 2.0L * z * d + cld(1.0L, 0.0L);
        z = z * z + c;
        if (std::abs(z) > 1.0e6L) return false;
    }
    z_out = z;
    d_out = d;
    return true;
}

static bool newton_ld(const cld& c0, cld& root_out) {
    cld c = c0;
    for (int iter = 0; iter < 80; ++iter) {
        cld z, d;
        if (!eval_fd_ld(c, z, d)) return false;
        if (d == cld(0.0L, 0.0L)) return false;
        cld step = z / d;
        c -= step;
        if (std::abs(step) < 1.0e-18L) break;
        if (std::abs(step) > 1.0e3L) return false;
    }
    cld z, d;
    if (!eval_fd_ld(c, z, d)) return false;
    if (d == cld(0.0L, 0.0L)) return false;
    cld step = z / d;
    if (std::abs(step) > 1.0e-15L) return false;
    root_out = c;
    return true;
}

static bool newton_real(long double x0, long double& root_out) {
    long double x = x0;
    for (int iter = 0; iter < 80; ++iter) {
        long double z = 0.0L;
        long double d = 0.0L;
        for (int i = 0; i < PERIOD; ++i) {
            d = 2.0L * z * d + 1.0L;
            z = z * z + x;
            if (std::fabs(z) > 1.0e6L) return false;
        }
        if (d == 0.0L) return false;
        long double step = z / d;
        x -= step;
        if (std::fabs(step) < 1.0e-18L) break;
        if (std::fabs(step) > 1.0e3L) return false;
    }
    long double z = 0.0L;
    long double d = 0.0L;
    for (int i = 0; i < PERIOD; ++i) {
        d = 2.0L * z * d + 1.0L;
        z = z * z + x;
    }
    if (d == 0.0L) return false;
    long double step = z / d;
    if (std::fabs(step) > 1.0e-15L) return false;
    root_out = x;
    return true;
}

// Snap to real axis if Newton result is essentially real and real Newton confirms.
static cld maybe_snap_real(const cld& r) {
    if (std::fabs(r.imag()) < 1.0e-12L) {
        long double xr;
        if (newton_real(r.real(), xr) && std::fabs(xr - r.real()) < 1.0e-10L) {
            return cld(xr, 0.0L);
        }
    }
    return r;
}

struct Rect {
    double xlo, xhi, ylo, yhi;
};

static void solve_rect(const Rect& rect, std::vector<cld>& out) {
    double width = rect.xhi - rect.xlo;
    double height = rect.yhi - rect.ylo;
    if (width <= 0.0 || height <= 0.0) return;
    int cnt = count_rect(rect.xlo, rect.xhi, rect.ylo, rect.yhi);
    if (cnt == 0) return;
    if (cnt == 1) {
        cld centre(0.5L * (static_cast<long double>(rect.xlo) + static_cast<long double>(rect.xhi)),
                   0.5L * (static_cast<long double>(rect.ylo) + static_cast<long double>(rect.yhi)));
        cld root;
        if (newton_ld(centre, root)) {
            if (root.real() >= static_cast<long double>(rect.xlo) - 1.0e-9L &&
                root.real() <= static_cast<long double>(rect.xhi) + 1.0e-9L &&
                root.imag() >= static_cast<long double>(rect.ylo) - 1.0e-9L &&
                root.imag() <= static_cast<long double>(rect.yhi) + 1.0e-9L) {
                out.push_back(maybe_snap_real(root));
                return;
            }
        }
        // Newton failed or root outside: subdivide
    }
    if (width < 1.0e-12 && height < 1.0e-12) {
        // Last resort: Newton from centre
        cld centre(0.5L * (static_cast<long double>(rect.xlo) + static_cast<long double>(rect.xhi)),
                   0.5L * (static_cast<long double>(rect.ylo) + static_cast<long double>(rect.yhi)));
        cld root;
        if (newton_ld(centre, root)) out.push_back(maybe_snap_real(root));
        return;
    }
    double mx = 0.5 * (rect.xlo + rect.xhi);
    double my = 0.5 * (rect.ylo + rect.yhi);
    solve_rect(Rect{rect.xlo, mx, rect.ylo, my}, out);
    solve_rect(Rect{mx, rect.xhi, rect.ylo, my}, out);
    solve_rect(Rect{rect.xlo, mx, my, rect.yhi}, out);
    solve_rect(Rect{mx, rect.xhi, my, rect.yhi}, out);
}

static bool is_primitive(const cld& c) {
    cld z(0.0L, 0.0L);
    for (int k = 1; k <= PERIOD - 1; ++k) {
        z = z * z + c;
        if (std::abs(z) < 1.0e-7L) return false;
    }
    return true;
}

int main() {
    // Initial domain: length 5, offset so dyadic boundaries never hit 0 or -1.
    const double xlo0 = -2.43, xhi0 = 2.57;
    const double ylo0 = -2.37, yhi0 = 2.63;
    const int NX = 4;
    const int NY = 4;
    std::vector<std::vector<cld>> per_thread(NX * NY);
    #pragma omp parallel for schedule(dynamic)
    for (int idx = 0; idx < NX * NY; ++idx) {
        int ix = idx % NX;
        int iy = idx / NX;
        double xl = xlo0 + (xhi0 - xlo0) * ix / NX;
        double xh = xlo0 + (xhi0 - xlo0) * (ix + 1) / NX;
        double yl = ylo0 + (yhi0 - ylo0) * iy / NY;
        double yh = ylo0 + (yhi0 - ylo0) * (iy + 1) / NY;
        std::vector<cld> local;
        solve_rect(Rect{xl, xh, yl, yh}, local);
        per_thread[idx] = std::move(local);
    }
    std::vector<cld> all;
    for (auto& v : per_thread) {
        for (auto& r : v) all.push_back(r);
    }
    // Deduplicate (should be none), sorting by real then imag.
    std::sort(all.begin(), all.end(), [](const cld& a, const cld& b) {
        if (a.real() != b.real()) return a.real() < b.real();
        return a.imag() < b.imag();
    });
    std::vector<cld> uniq;
    for (auto& r : all) {
        if (!uniq.empty() && std::abs(r - uniq.back()) < 1.0e-10L) continue;
        uniq.push_back(r);
    }
    std::vector<cld> centres;
    for (auto& r : uniq) {
        if (is_primitive(r)) centres.push_back(r);
    }
    std::sort(centres.begin(), centres.end(), [](const cld& a, const cld& b) {
        if (a.real() != b.real()) return a.real() < b.real();
        return a.imag() < b.imag();
    });
    {
        std::ofstream out("centres.csv");
        out << "x,y\n";
        out << std::fixed << std::setprecision(17);
        for (auto& r : centres) {
            long double y = (r.imag() == 0.0L) ? 0.0L : r.imag();
            out << r.real() << "," << y << "\n";
        }
    }
    long long real_count = 0;
    for (auto& r : centres) {
        if (r.imag() == 0.0L) ++real_count;
    }
    {
        std::ofstream out("results.json");
        out << "{\"centres\": " << centres.size() << ", \"real\": " << real_count << "}\n";
    }
    return 0;
}
