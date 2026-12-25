#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <vector>

using cd = std::complex<double>;
using cld = std::complex<long double>;

static cd eval_f_double(cd c) {
    cd z(0.0, 0.0);
    for (int k = 0; k < 12; ++k) {
        z = z * z + c;
        // Rescale to a fixed large magnitude by a positive real factor:
        // this preserves the argument and avoids overflow. The next
        // square has magnitude 1e6, so the +c term is negligible.
        if (std::abs(z) > 1000.0) z *= (1000.0 / std::abs(z));
    }
    return z;
}

static cld eval_f_ld(cld c, cld *deriv) {
    cld z(0.0L, 0.0L);
    cld dz(0.0L, 0.0L);
    for (int k = 0; k < 12; ++k) {
        dz = 2.0L * z * dz + 1.0L;
        z = z * z + c;
    }
    if (deriv) *deriv = dz;
    return z;
}

static bool newton_ld(cld start, cld &out) {
    cld c = start;
    for (int it = 0; it < 200; ++it) {
        cld df;
        cld f = eval_f_ld(c, &df);
        if (!std::isfinite(c.real()) || !std::isfinite(c.imag()) ||
            !std::isfinite(f.real()) || !std::isfinite(f.imag()) ||
            !std::isfinite(df.real()) || !std::isfinite(df.imag())) {
            return false;
        }
        if (std::abs(df) == 0.0L) return false;
        cld step = f / df;
        c -= step;
        if (std::abs(step) < 1e-18L) {
            cld df2;
            cld f2 = eval_f_ld(c, &df2);
            if (std::abs(f2) < 1e-12L) {
                out = c;
                return true;
            }
        }
        if (std::abs(c) > 10.0L) return false;
    }
    cld df;
    cld f = eval_f_ld(c, &df);
    if (std::abs(f) < 1e-12L) {
        out = c;
        return true;
    }
    return false;
}

static bool newton_real_ld(long double start, long double &out) {
    long double x = start;
    for (int it = 0; it < 200; ++it) {
        long double z = 0.0L;
        long double dz = 0.0L;
        for (int k = 0; k < 12; ++k) {
            dz = 2.0L * z * dz + 1.0L;
            z = z * z + x;
        }
        if (dz == 0.0L || !std::isfinite(z) || !std::isfinite(dz)) return false;
        long double step = z / dz;
        x -= step;
        if (std::abs(step) < 1e-19L) {
            long double zz = 0.0L;
            for (int k = 0; k < 12; ++k) zz = zz * zz + x;
            if (std::abs(zz) < 1e-18L) {
                out = x;
                return true;
            }
            if (it > 20 && std::abs(zz) < 1e-12L) {
                out = x;
                return true;
            }
        }
        if (std::abs(x) > 10.0L) return false;
    }
    long double zz = 0.0L;
    for (int k = 0; k < 12; ++k) zz = zz * zz + x;
    if (std::abs(zz) < 1e-14L) {
        out = x;
        return true;
    }
    return false;
}

struct Rect {
    double x0, x1, y0, y1;
};

// Count roots inside rect by winding number of f around CCW boundary.
// Segments are split recursively using the midpoint, so rapid argument
// changes (which can wrap around by > pi over a long segment) are
// resolved instead of being mistaken for a small change.
static int winding_count(const Rect &r, bool &boundary_root) {
    boundary_root = false;
    double total = 0.0;
    cd corners[4] = {cd(r.x0, r.y0), cd(r.x1, r.y0), cd(r.x1, r.y1),
                     cd(r.x0, r.y1)};
    auto delta_angle = [](cd a, cd b) {
        return std::atan2(a.real() * b.imag() - a.imag() * b.real(),
                          a.real() * b.real() + a.imag() * b.imag());
    };
    struct Frame { cd a, b, fa, fb; int depth; };
    std::vector<Frame> stack;
    for (int e = 0; e < 4; ++e)
        stack.push_back(Frame{corners[e], corners[(e + 1) % 4],
                              eval_f_double(corners[e]),
                              eval_f_double(corners[(e + 1) % 4]), 0});
    while (!stack.empty()) {
        Frame fr = stack.back();
        stack.pop_back();
        if (std::abs(fr.fa) < 1e-12 || std::abs(fr.fb) < 1e-12)
            boundary_root = true;
        cd m = (fr.a + fr.b) * 0.5;
        cd fm = eval_f_double(m);
        if (std::abs(fm) < 1e-12) boundary_root = true;
        double d1 = delta_angle(fr.fa, fm);
        double d2 = delta_angle(fm, fr.fb);
        double len = std::abs(fr.b - fr.a);
        bool need_split = (len > 0.001) || std::abs(d1) > 0.5 ||
                         std::abs(d2) > 0.5 ||
                         std::abs(fm) < 0.3 * std::min(std::abs(fr.fa),
                                                        std::abs(fr.fb));
        if (need_split && fr.depth < 24 && len > 1e-12) {
            stack.push_back(Frame{fr.a, m, fr.fa, fm, fr.depth + 1});
            stack.push_back(Frame{m, fr.b, fm, fr.fb, fr.depth + 1});
        } else {
            total += d1 + d2;
        }
    }
    long n = std::lround(total / (2.0 * std::acos(-1.0)));
    return static_cast<int>(n);
}

int main() {
    std::vector<cld> roots;
    std::queue<Rect> work;
    // Outer square well away from all roots (|c| <= 2 for a root,
    // and roots accumulate near -2, so -2 would be a bad boundary).
    work.push(Rect{-3.0, 3.0, -3.0, 3.0});
    while (!work.empty()) {
        Rect r = work.front();
        work.pop();
        bool boundary_root = false;
        int cnt = winding_count(r, boundary_root);
        if (cnt == 0) continue;
        double w = r.x1 - r.x0;
        double h = r.y1 - r.y0;
        bool try_newton = (cnt == 1 && !boundary_root && w <= 0.02 && h <= 0.02);
        if (try_newton) {
            bool found = false;
            // Try centre first, then a 3x3 grid inside the cell.
            for (int i = 0; i < 25 && !found; ++i) {
                double fx = 0.1 + 0.2 * (i % 5);
                double fy = 0.1 + 0.2 * (i / 5);
                cld start((long double)(r.x0 + fx * w),
                          (long double)(r.y0 + fy * h));
                cld out;
                if (newton_ld(start, out) &&
                    out.real() > (long double)(r.x0 - 1e-9L) &&
                    out.real() < (long double)(r.x1 + 1e-9L) &&
                    out.imag() > (long double)(r.y0 - 1e-9L) &&
                    out.imag() < (long double)(r.y1 + 1e-9L)) {
                    roots.push_back(out);
                    found = true;
                }
            }
            if (found) continue;
            // fall through to subdivide
        }
        // Subdivide into 9 (ternary split avoids y=0 / dyadic boundaries).
        double xs[2] = {r.x0 + w / 3.0, r.x0 + 2.0 * w / 3.0};
        double ys[2] = {r.y0 + h / 3.0, r.y0 + 2.0 * h / 3.0};
        double boundsx[4] = {r.x0, xs[0], xs[1], r.x1};
        double boundsy[4] = {r.y0, ys[0], ys[1], r.y1};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                work.push(Rect{boundsx[i], boundsx[i + 1], boundsy[j],
                               boundsy[j + 1]});
    }

    // Deduplicate (cells are disjoint, but guard anyway).
    std::sort(roots.begin(), roots.end(), [](const cld &a, const cld &b) {
        if (std::abs(a.real() - b.real()) > 1e-12L) return a.real() < b.real();
        return a.imag() < b.imag();
    });
    std::vector<cld> uniq;
    for (const cld &r : roots) {
        if (uniq.empty() || std::abs(r - uniq.back()) > 1e-9L)
            uniq.push_back(r);
    }

    // Keep only primitive period 12: no z_k == 0 for 1 <= k <= 11.
    std::vector<std::pair<long double, long double>> centres;
    int real_count = 0;
    for (cld c : uniq) {
        cld z(0.0L, 0.0L);
        bool early = false;
        for (int k = 1; k <= 11; ++k) {
            z = z * z + c;
            if (std::abs(z) < 1e-11L) { early = true; break; }
        }
        if (early) continue;
        // Snap genuine real-axis roots: polish on the real axis.
        if (std::abs(c.imag()) < 1e-11L) {
            long double xr;
            if (newton_real_ld(c.real(), xr)) {
                centres.emplace_back(xr, 0.0L);
                ++real_count;
                continue;
            }
        }
        centres.emplace_back(c.real(), c.imag());
        if (std::abs(c.imag()) < 1e-11L) ++real_count;
    }

    std::ofstream csv("centres.csv");
    csv << "x,y\n";
    csv << std::fixed << std::setprecision(17);
    for (auto &p : centres) {
        long double y = p.second;
        if (std::abs(y) < 1e-17L) y = 0.0L;
        csv << std::setprecision(17) << (double)p.first << ","
            << std::setprecision(17) << (double)y << "\n";
    }
    csv.close();

    std::ofstream js("results.json");
    js << "{\"centres\": " << centres.size()
       << ", \"real\": " << real_count << "}\n";
    js.close();
    return 0;
}
