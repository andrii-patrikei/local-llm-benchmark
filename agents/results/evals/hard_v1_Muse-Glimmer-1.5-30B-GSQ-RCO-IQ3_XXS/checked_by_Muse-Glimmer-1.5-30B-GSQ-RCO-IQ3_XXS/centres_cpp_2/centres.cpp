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
    cd z = 0;
    cd dz = 0;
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

// winding number of P12 on rectangle boundary (CCW), using adaptive sampling.
// Returns -1 if not reliable (need larger N / split).
static int winding(const double x0, const double y0, const double x1, const double y1) {
    // try increasing N per edge
    for (int N : {16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072}) {
        double total = 0.0;
        double maxinc = 0.0;
        cd prev = evalP(cd(x0, y0));
        if (prev == cd(0,0)) return -1;
        prev /= std::abs(prev);
        // generate points in order
        // edges: bottom, right, top, left; points excluding final duplicate of start
        auto process_point = [&](cd c_in) {
            cd cur = evalP(c_in);
            if (cur == cd(0,0)) { maxinc = 1e30; return; }
            cur /= std::abs(cur);
            double cross = (double)(prev.real() * cur.imag() - prev.imag() * cur.real());
            double dot = (double)(prev.real() * cur.real() + prev.imag() * cur.imag());
            double inc = std::atan2(cross, dot);
            total += inc;
            if (std::fabs(inc) > maxinc) maxinc = std::fabs(inc);
            prev = cur;
        };
        for (int i = 1; i <= N; ++i) {
            double t = (double)i / N;
            process_point(cd(x0 + (x1 - x0) * t, y0));
        }
        for (int i = 1; i <= N; ++i) {
            double t = (double)i / N;
            process_point(cd(x1, y0 + (y1 - y0) * t));
        }
        for (int i = 1; i <= N; ++i) {
            double t = (double)i / N;
            process_point(cd(x1 - (x1 - x0) * t, y1));
        }
        for (int i = 1; i < N; ++i) {
            double t = (double)i / N;
            process_point(cd(x0, y1 - (y1 - y0) * t));
        }
        // last point returns to start, already counted? We included i=N for top/left? left loop i<N, need final start point:
        process_point(cd(x0, y0));
        if (maxinc < 1.0) {
            long long w = llround(total / (2.0 * M_PI));
            if (std::fabs(total / (2.0 * M_PI) - (double)w) > 0.05) return -1;
            return (int)w;
        }
        // else try larger N
    }
    return -1;
}

static bool newton(cd &c) {
    for (int it = 0; it < 200; ++it) {
        cd d;
        cd p = evalP(c, &d);
        if (std::abs(p) < 1e-15) return true;
        if (std::abs(d) == 0) return false;
        cd step = p / d;
        c -= step;
        if (std::abs(step) < 1e-15) {
            cd d2; cd p2 = evalP(c, &d2);
            return std::abs(p2) < 1e-12;
        }
    }
    cd d; cd p = evalP(c, &d);
    return std::abs(p) < 1e-12;
}

struct Rect { double x0, y0, x1, y1; int depth; };

int main() {
    std::vector<cd> roots;
    std::vector<Rect> stack;
    stack.push_back({-2.0, -2.0, 2.0, 2.0, 0});
    long long visited = 0;
    while (!stack.empty()) {
        Rect r = stack.back(); stack.pop_back();
        ++visited;
        int w = winding(r.x0, r.y0, r.x1, r.y1);
        if (w == 0) continue;
        double diam = std::max(r.x1 - r.x0, r.y1 - r.y0);
        if (w == 1 && diam < 1e-4 && r.depth >= 5) {
            cd c((r.x0 + r.x1) * 0.5, (r.y0 + r.y1) * 0.5);
            if (newton(c)) {
                roots.push_back(c);
            } else {
                // split further
                double dx = (r.x1 - r.x0) / 3.0;
                double dy = (r.y1 - r.y0) / 3.0;
                for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
                    stack.push_back({r.x0 + i*dx, r.y0 + j*dy, r.x0 + (i+1)*dx, r.y0 + (j+1)*dy, r.depth+1});
            }
            continue;
        }
        if (r.depth >= 14) {
            // fallback: Newton from center (should be one root)
            if (w == 1) {
                cd c((r.x0 + r.x1) * 0.5, (r.y0 + r.y1) * 0.5);
                if (newton(c)) roots.push_back(c);
            }
            continue;
        }
        // split into 9
        double dx = (r.x1 - r.x0) / 3.0;
        double dy = (r.y1 - r.y0) / 3.0;
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
            stack.push_back({r.x0 + i*dx, r.y0 + j*dy, r.x0 + (i+1)*dx, r.y0 + (j+1)*dy, r.depth+1});
        if (visited % 200 == 0) std::cerr << "visited=" << visited << " stack=" << stack.size() << " roots=" << roots.size() << "\n";
    }
    std::cerr << "total roots found: " << roots.size() << " visited=" << visited << "\n";
    // Deduplicate (should not happen)
    std::vector<cd> uniq;
    for (auto c : roots) {
        bool dup = false;
        for (auto u : uniq) if (std::abs(c - u) < 1e-9) { dup = true; break; }
        if (!dup) uniq.push_back(c);
    }
    // Filter primitive period 12: no z_k == 0 for k in {1,2,3,4,6}
    std::vector<cd> centres;
    for (auto c : uniq) {
        cd z = 0;
        bool lower = false;
        for (int n = 1; n <= 11; ++n) {
            z = z * z + c;
            if (n == 1 || n == 2 || n == 3 || n == 4 || n == 6) {
                if (std::abs(z) < 1e-9) { lower = true; break; }
            }
        }
        if (!lower) centres.push_back(c);
    }
    // Polish once more and snap real axis
    std::vector<cd> final;
    int realCount = 0;
    for (auto c : centres) {
        cd cc = c;
        newton(cc);
        // snap y if very close to 0
        if (std::fabs(cc.imag()) < 1e-12) {
            cc = cd(cc.real(), 0.0);
            // re-polish on real axis? Newton complex from real stays real
            newton(cc);
            if (std::fabs(cc.imag()) < 1e-12) cc = cd(cc.real(), 0.0);
        }
        if (cc.imag() == 0.0) ++realCount;
        final.push_back(cc);
    }
    std::ofstream out("centres.csv");
    out << "x,y\n";
    out << std::fixed << std::setprecision(15);
    for (auto c : final) {
        out << c.real() << "," << (c.imag() == 0.0 ? 0.0 : c.imag()) << "\n";
    }
    out.close();
    std::ofstream j("results.json");
    j << "{\"centres\": " << final.size() << ", \"real\": " << realCount << "}\n";
    j.close();
    std::cerr << "centres=" << final.size() << " real=" << realCount << "\n";
    return 0;
}
