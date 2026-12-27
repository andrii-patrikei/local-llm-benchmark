#include <complex>
#include <vector>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <string>

using cd = std::complex<long double>;

static cd evalP(cd c, cd* deriv = nullptr) {
    cd z = 0.0L;
    cd dz = 0.0L;
    for (int n = 1; n <= 12; ++n) {
        if (deriv) {
            cd nd = 2.0L * z * dz + 1.0L;
            dz = nd;
        }
        z = z * z + c;
    }
    if (deriv) *deriv = dz;
    return z;
}

// Winding number of P12 on rectangle boundary (CCW).
// Returns -1 if not reliable (zero / non-finite on boundary, or increments
// still too large at the largest N tried).
static int winding(const long double x0, const long double y0,
                   const long double x1, const long double y1) {
    for (long long N = 16; N <= 128; N *= 2) {
        long double total = 0.0L;
        long double maxinc = 0.0L;
        cd prev = evalP(cd(x0, y0));
        if (!(std::abs(prev) > 0.0L) || !std::isfinite(std::abs(prev))) return -1;
        auto process_point = [&](cd c_in) -> bool {
            cd cur = evalP(c_in);
            if (!(std::abs(cur) > 0.0L) || !std::isfinite(std::abs(cur))) return false;
            long double cross = prev.real() * cur.imag() - prev.imag() * cur.real();
            long double dot = prev.real() * cur.real() + prev.imag() * cur.imag();
            long double inc = std::atan2(cross, dot);
            total += inc;
            if (std::fabs(inc) > maxinc) maxinc = std::fabs(inc);
            prev = cur;
            return true;
        };
        bool ok = true;
        for (long long i = 1; i <= N; ++i) {
            long double t = (long double)i / (long double)N;
            if (!process_point(cd(x0 + (x1 - x0) * t, y0))) { ok = false; break; }
        }
        if (ok) for (long long i = 1; i <= N; ++i) {
            long double t = (long double)i / (long double)N;
            if (!process_point(cd(x1, y0 + (y1 - y0) * t))) { ok = false; break; }
        }
        if (ok) for (long long i = 1; i <= N; ++i) {
            long double t = (long double)i / (long double)N;
            if (!process_point(cd(x1 - (x1 - x0) * t, y1))) { ok = false; break; }
        }
        if (ok) for (long long i = 1; i < N; ++i) {
            long double t = (long double)i / (long double)N;
            if (!process_point(cd(x0, y1 - (y1 - y0) * t))) { ok = false; break; }
        }
        if (ok) if (!process_point(cd(x0, y0))) ok = false;
        if (!ok) return -1;
        if (maxinc < 0.4L) {
            long double wld = total / (2.0L * std::acos(-1.0L));
            long long w = llround(wld);
            if (std::fabs(wld - (long double)w) > 0.05L) return -1;
            return (int)w;
        }
    }
    return -1;
}

static bool newton(cd &c) {
    for (int it = 0; it < 200; ++it) {
        cd d;
        cd p = evalP(c, &d);
        if (std::abs(p) < 1e-19L) return true;
        if (std::abs(d) == 0.0L) return false;
        cd step = p / d;
        c -= step;
        if (std::abs(step) < 1e-18L) return true;
    }
    cd d; cd p = evalP(c, &d);
    return std::abs(p) < 1e-12L;
}

struct Rect { long double x0, y0, x1, y1; int depth; };

int main() {
    std::vector<cd> roots;
    std::vector<Rect> stack;
    stack.push_back({-2.1L, -2.1L, 2.1L, 2.1L, 0});
    long long visited = 0;
    while (!stack.empty()) {
        Rect r = stack.back(); stack.pop_back();
        ++visited;
        int w = winding(r.x0, r.y0, r.x1, r.y1);
        if (w == 0) continue;
        long double diam = std::max(r.x1 - r.x0, r.y1 - r.y0);
        if (w == 1 && diam < 1e-6L) {
            cd c((r.x0 + r.x1) * 0.5L, (r.y0 + r.y1) * 0.5L);
            if (newton(c) && c.real() >= r.x0 - 1e-12L && c.real() <= r.x1 + 1e-12L &&
                c.imag() >= r.y0 - 1e-12L && c.imag() <= r.y1 + 1e-12L) {
                roots.push_back(c);
                continue;
            }
            // fall through to split
        }
        if (r.depth >= 40) {
            if (w == 1) {
                cd c((r.x0 + r.x1) * 0.5L, (r.y0 + r.y1) * 0.5L);
                if (newton(c)) roots.push_back(c);
            }
            continue;
        }
        long double dx = (r.x1 - r.x0) / 3.0L;
        long double dy = (r.y1 - r.y0) / 3.0L;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                stack.push_back({r.x0 + i * dx, r.y0 + j * dy,
                                r.x0 + (i + 1) * dx, r.y0 + (j + 1) * dy,
                                r.depth + 1});
        if (visited % 2000 == 0) std::cerr << "visited=" << visited << " stack=" << stack.size() << " roots=" << roots.size() << "\n";
    }
    std::cerr << "total roots found: " << roots.size() << " visited=" << visited << "\n";
    std::vector<cd> uniq;
    for (auto c : roots) {
        bool dup = false;
        for (auto u : uniq) if (std::abs(c - u) < 1e-10L) { dup = true; break; }
        if (!dup) uniq.push_back(c);
    }
    // Supplement with a fine real-axis scan: sign changes of the real
    // polynomial on [-2, 1/4], refined by Newton. This recovers real
    // roots very close to the outer boundary, where the winding test
    // on cells touching x = -2 never becomes reliable.
    {
        const long double step = 5e-7L;
        long double prevx = -2.0L;
        long double prev = evalP(cd(prevx, 0.0L)).real();
        for (long long i = 1; i * step <= 2.25L; ++i) {
            long double x = -2.0L + step * (long double)i;
            long double v = evalP(cd(x, 0.0L)).real();
            if (prev == 0.0L || (prev < 0.0L && v > 0.0L) || (prev > 0.0L && v < 0.0L)) {
                cd c(x, 0.0L);
                if (newton(c)) {
                    bool dup = false;
                    for (auto u : uniq) if (std::abs(c - u) < 1e-10L) { dup = true; break; }
                    if (!dup) uniq.push_back(c);
                }
            }
            prevx = x; prev = v;
        }
    }
    std::vector<cd> centres;
    for (auto c : uniq) {
        cd z = 0.0L;
        bool lower = false;
        for (int n = 1; n <= 11; ++n) {
            z = z * z + c;
            if (n == 1 || n == 2 || n == 3 || n == 4 || n == 6) {
                if (std::abs(z) < 1e-9L) { lower = true; break; }
            }
        }
        if (!lower) centres.push_back(c);
    }
    std::vector<cd> final;
    int realCount = 0;
    for (auto c : centres) {
        cd cc = c;
        newton(cc);
        if (std::fabs(cc.imag()) < 1e-12L) {
            cc = cd(cc.real(), 0.0L);
            newton(cc);
            if (std::fabs(cc.imag()) < 1e-12L) cc = cd(cc.real(), 0.0L);
        }
        if (cc.imag() == 0.0L) ++realCount;
        final.push_back(cc);
    }
    std::ofstream out("centres.csv");
    out << "x,y\n";
    out << std::fixed << std::setprecision(17);
    for (auto c : final) {
        out << (double)c.real() << "," << (c.imag() == 0.0L ? 0.0 : (double)c.imag()) << "\n";
    }
    out.close();
    std::ofstream j("results.json");
    j << "{\"centres\": " << final.size() << ", \"real\": " << realCount << "}\n";
    j.close();
    std::cerr << "centres=" << final.size() << " real=" << realCount << "\n";
    return 0;
}
