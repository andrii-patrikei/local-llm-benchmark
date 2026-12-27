#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>
#include <algorithm>

using cd = std::complex<double>;
const double PI = 3.141592653589793238462643383279502884;
const double GOLD = 0.6180339887498948482; // (sqrt(5)-1)/2

// Scaled evaluation of z12(c) and its logarithmic derivative.
// z = w * 2^e, dz = dw * 2^ed, with 1 <= |w|,|dw| < 2, so no overflow.
struct ScaledEval {
    bool isZero = false;
    double angle = 0.0;
    double logderiv = 0.0; // |F'(c)/F(c)|
    double logmag = 0.0; // log2|F(c)| approx (within 1)
};

static ScaledEval eval_scaled(cd c) {
    if (c == cd(0.0, 0.0)) {
        return ScaledEval{true, 0.0, 0.0};
    }
    double e = std::floor(std::log2(std::abs(c)));
    cd w = c * std::pow(2.0, -e);
    cd dw = cd(1.0, 0.0);
    double ed = 0.0; // dz1 = 1
    for (int i = 1; i < 12; ++i) {
        cd w_old = w;
        double e_old = e;
        cd val = w_old * w_old;
        if (2.0 * e_old < 60.0) val += c * std::pow(2.0, -2.0 * e_old);
        if (val == cd(0.0, 0.0)) return ScaledEval{true, 0.0, 0.0};
        double k = std::floor(std::log2(std::abs(val)));
        w = val * std::pow(2.0, -k);
        e = 2.0 * e_old + k;
        // dz_next = 2*z*dz + 1 = (2*w_old*dw)*2^{e_old+ed} + 1
        cd vald = 2.0 * w_old * dw;
        if (e_old + ed < 60.0) vald += cd(1.0, 0.0) * std::pow(2.0, -(e_old + ed));
        if (vald == cd(0.0, 0.0)) return ScaledEval{true, 0.0, 0.0};
        double kd = std::floor(std::log2(std::abs(vald)));
        dw = vald * std::pow(2.0, -kd);
        ed = (e_old + ed) + kd;
    }
    double ld;
    if (ed - e > 20.0) ld = 1e9;
    else if (ed - e < -20.0) ld = 0.0;
    else ld = std::abs(dw / w) * std::pow(2.0, ed - e);
    return ScaledEval{false, std::atan2(w.imag(), w.real()), ld, e};
}

// Direct evaluation of F(c)=z12(c) and F'(c), for Newton (near a root, bounded).
static void eval_fd(cd c, cd &f, cd &df) {
    cd z = cd(0.0, 0.0);
    cd dz = cd(0.0, 0.0);
    for (int i = 0; i < 12; ++i) {
        cd znext = z * z + c;
        cd dznext = 2.0 * z * dz + cd(1.0, 0.0);
        z = znext;
        dz = dznext;
    }
    f = z;
    df = dz;
}

static double wrap_angle(double d) {
    while (d > PI) d -= 2.0 * PI;
    while (d <= -PI) d += 2.0 * PI;
    return d;
}

// Total argument change of F along segment p0->p1, recursively subdividing.
// Returns NaN if F is zero on the segment or depth is exceeded.
static double trace_segment(cd p0, cd p1, int depth, double tol) {
    ScaledEval a = eval_scaled(p0);
    ScaledEval b = eval_scaled(p1);
    if (a.isZero || b.isZero) return std::numeric_limits<double>::quiet_NaN();
    cd m = (p0 + p1) * 0.5;
    ScaledEval mid = eval_scaled(m);
    if (mid.isZero) return std::numeric_limits<double>::quiet_NaN();
    double d1 = wrap_angle(mid.angle - a.angle);
    double d2 = wrap_angle(b.angle - mid.angle);
    double seglen = std::abs(p1 - p0);
    double maxld = std::max(a.logderiv, std::max(mid.logderiv, b.logderiv));
    if (std::abs(d1) < tol && std::abs(d2) < tol && seglen * maxld < tol) {
        return d1 + d2;
    }
    if (depth >= 50) {
        return d1 + d2; // segment extremely short; fall back
    }
    double left = trace_segment(p0, m, depth + 1, tol);
    double right = trace_segment(m, p1, depth + 1, tol);
    if (std::isnan(left) || std::isnan(right)) return std::numeric_limits<double>::quiet_NaN();
    return left + right;
}

struct Box {
    double x0, x1, y0, y1;
};

static bool winding_count(const Box &b, int &count) {
    double tol = (std::max(b.x1 - b.x0, b.y1 - b.y0) < 0.2) ? 0.35 : 0.7;
    cd p0(b.x0, b.y0), p1(b.x1, b.y0), p2(b.x1, b.y1), p3(b.x0, b.y1);
    double total = 0.0;
    double s;
    s = trace_segment(p0, p1, 0, tol);
    if (std::isnan(s)) return false;
    total += s;
    s = trace_segment(p1, p2, 0, tol);
    if (std::isnan(s)) return false;
    total += s;
    s = trace_segment(p2, p3, 0, tol);
    if (std::isnan(s)) return false;
    total += s;
    s = trace_segment(p3, p0, 0, tol);
    if (std::isnan(s)) return false;
    total += s;
    double nearest = std::round(total / (2.0 * PI));
    if (std::abs(total / (2.0 * PI) - nearest) > 0.15) return false;
    count = static_cast<int>(nearest);
    return true;
}

static bool newton_root(cd start, cd &root) {
    cd c = start;
    for (int iter = 0; iter < 100; ++iter) {
        cd f, df;
        eval_fd(c, f, df);
        if (df == cd(0.0, 0.0)) return false;
        cd step = f / df;
        c -= step;
        if (std::abs(step) < 5e-16) {
            // verify residual
            cd f2, df2;
            eval_fd(c, f2, df2);
            if (std::abs(f2) < 1e-11) { root = c; return true; }
            // one more iteration if residual not tiny but step was tiny?
            if (std::abs(f2) < 1e-9) { root = c; return true; }
            return false;
        }
        if (std::abs(c) > 10.0) return false;
    }
    return false;
}

static bool verify_period(cd c) {
    cd z = cd(0.0, 0.0);
    for (int i = 1; i <= 12; ++i) {
        z = z * z + c;
        if (i < 12 && std::abs(z) < 1e-9) return false;
        if (i == 12 && std::abs(z) > 1e-9) return false;
    }
    return true;
}

static void collect_roots(double fx, double fy, std::vector<cd> &roots) {
    std::vector<Box> stack;
    stack.push_back(Box{-2.0, 2.0, -2.0, 2.0});
    while (!stack.empty()) {
        Box b = stack.back();
        stack.pop_back();
        int count = 0;
        bool ok = winding_count(b, count);
        if (!ok) {
            double xm = b.x0 + fx * (b.x1 - b.x0);
            double ym = b.y0 + fy * (b.y1 - b.y0);
            stack.push_back(Box{b.x0, xm, b.y0, ym});
            stack.push_back(Box{xm, b.x1, b.y0, ym});
            stack.push_back(Box{b.x0, xm, ym, b.y1});
            stack.push_back(Box{xm, b.x1, ym, b.y1});
            continue;
        }
        if (count == 0) continue;
        double width = b.x1 - b.x0;
        double height = b.y1 - b.y0;
        double mx = 0.5 * (b.x0 + b.x1);
        double my = 0.5 * (b.y0 + b.y1);
        if (count == 1 && std::max(width, height) < 0.01) {
            cd r;
            if (newton_root(cd(mx, my), r)) {
                if (r.real() >= b.x0 - 1e-9 && r.real() <= b.x1 + 1e-9 &&
                    r.imag() >= b.y0 - 1e-9 && r.imag() <= b.y1 + 1e-9 &&
                    verify_period(r)) {
                    roots.push_back(r);
                    continue;
                }
            }
        }
        if (std::max(width, height) < 1e-11) {
            continue;
        }
        double xm = b.x0 + fx * (b.x1 - b.x0);
        double ym = b.y0 + fy * (b.y1 - b.y0);
        stack.push_back(Box{b.x0, xm, b.y0, ym});
        stack.push_back(Box{xm, b.x1, b.y0, ym});
        stack.push_back(Box{b.x0, xm, ym, b.y1});
        stack.push_back(Box{xm, b.x1, ym, b.y1});
    }
}

static void collect_grid(std::vector<cd> &roots) {
    for (int ix = -200; ix <= 200; ++ix) {
        for (int iy = -200; iy <= 200; ++iy) {
            cd r;
            if (newton_root(cd(ix * 0.01, iy * 0.01), r) && verify_period(r)) {
                bool dup = false;
                for (cd q : roots) if (std::abs(r - q) < 1e-9) { dup = true; break; }
                if (!dup) roots.push_back(r);
            }
        }
    }
}

int main() {
    std::vector<cd> roots;
    collect_roots(GOLD, GOLD, roots);
    collect_grid(roots);

    std::sort(roots.begin(), roots.end(), [](const cd &a, const cd &b) {
        if (a.real() != b.real()) return a.real() < b.real();
        return a.imag() < b.imag();
    });

    // Deduplicate (distance < 1e-9)
    std::vector<cd> uniq;
    for (cd r : roots) {
        bool dup = false;
        for (cd q : uniq) {
            if (std::abs(r - q) < 1e-9) { dup = true; break; }
        }
        if (!dup) uniq.push_back(r);
    }
    roots.swap(uniq);

    // Snap real roots to exactly 0 imaginary part, verified by a real Newton.
    long real_count = 0;
    for (auto &r : roots) {
        if (std::abs(r.imag()) < 1e-9) {
            double x = r.real();
            for (int it = 0; it < 60; ++it) {
                double z = 0.0, dz = 0.0;
                for (int i = 0; i < 12; ++i) {
                    double zn = z * z + x;
                    double dzn = 2.0 * z * dz + 1.0;
                    z = zn; dz = dzn;
                }
                if (dz == 0.0) break;
                double step = z / dz;
                x -= step;
                if (std::abs(step) < 5e-16) break;
            }
            // verify real root
            double z = 0.0;
            bool ok = true;
            for (int i = 1; i <= 12; ++i) {
                z = z * z + x;
                if (i < 12 && std::abs(z) < 1e-9) ok = false;
                if (i == 12 && std::abs(z) > 1e-9) ok = false;
            }
            if (ok) {
                r = cd(x, 0.0);
                ++real_count;
            }
        }
    }

    std::ofstream out("centres.csv");
    out << "x,y\n";
    out << std::fixed << std::setprecision(17);
    for (auto &r : roots) {
        out << r.real() << ',' << r.imag() << "\n";
    }
    out.close();

    std::ofstream js("results.json");
    js << "{\"centres\": " << roots.size() << ", \"real\": " << real_count << "}\n";
    js.close();

    std::cout << "centres=" << roots.size() << " real=" << real_count << "\n";
    return 0;
}
