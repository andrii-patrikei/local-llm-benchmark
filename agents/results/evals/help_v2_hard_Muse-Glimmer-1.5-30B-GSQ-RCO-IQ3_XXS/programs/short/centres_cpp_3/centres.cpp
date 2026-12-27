#include <complex>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <algorithm>
#include <vector>
#include <string>
#include <cstring>

using cd = std::complex<double>;
using cld = std::complex<long double>;

// Scaled evaluation: z = u * exp(L), |u|=1 (u=0 means z=0 exactly).
struct Scaled { cd u; double L; bool zero; };
static Scaled evalScaled(const cd& c) {
    Scaled s{cd(0,0), 0.0, true};
    for (int i = 0; i < 12; ++i) {
        if (s.zero) {
            if (c == cd(0,0)) { s.zero = true; }
            else { double a = std::abs(c); s.u = c / a; s.L = std::log(a); s.zero = false; }
        } else {
            double twoL = 2.0 * s.L;
            cd w;
            if (twoL > 50.0) {
                w = s.u * s.u; // c*exp(-2L) negligible
                s.u = w; s.L = twoL; s.zero = false;
            } else {
                w = s.u * s.u + c * std::exp(-twoL);
                if (w == cd(0,0)) { s.zero = true; s.u = cd(0,0); s.L = 0.0; }
                else { double a = std::abs(w); s.u = w / a; s.L = twoL + std::log(a); s.zero = false; }
            }
        }
    }
    return s;
}
static cld evalPl(const cld& c) {
    cld z = 0.0L;
    for (int i = 0; i < 12; ++i) z = z * z + c;
    return z;
}
static std::pair<cld, cld> evalPDl(const cld& c) {
    cld z = 0.0L, w = 0.0L;
    for (int i = 0; i < 12; ++i) {
        cld zn = z * z + c;
        cld wn = 2.0L * z * w + 1.0L;
        z = zn; w = wn;
    }
    return {z, w};
}

static double angleDiffScaled(const Scaled& a, const Scaled& b) {
    cd r = b.u / a.u;
    return std::atan2(r.imag(), r.real());
}
static double edgeAngle(const cd& a, const cd& b, int depth) {
    cd m = 0.5 * (a + b);
    Scaled pa = evalScaled(a);
    Scaled pm = evalScaled(m);
    Scaled pb = evalScaled(b);
    if (pa.zero || pm.zero || pb.zero) {
        if (depth >= 25) return 0.0;
        return edgeAngle(a, m, depth + 1) + edgeAngle(m, b, depth + 1);
    }
    double d1 = angleDiffScaled(pa, pm);
    double d2 = angleDiffScaled(pm, pb);
    if ((std::fabs(d1) < 0.1 && std::fabs(d2) < 0.1) || depth >= 25) return d1 + d2;
    return edgeAngle(a, m, depth + 1) + edgeAngle(m, b, depth + 1);
}
struct Box { double x0, x1, y0, y1; };
static int winding(const Box& b) {
    cd bl(b.x0, b.y0), br(b.x1, b.y0), tr(b.x1, b.y1), tl(b.x0, b.y1);
    double total = edgeAngle(bl, br, 0) + edgeAngle(br, tr, 0) +
                   edgeAngle(tr, tl, 0) + edgeAngle(tl, bl, 0);
    return (int)std::lround(total / (2.0 * M_PI));
}

static bool newtonRoot(cld start, cld& out) {
    cld c = start;
    long double lastStep = 1e30L;
    for (int it = 0; it < 80; ++it) {
        auto pr = evalPDl(c);
        cld p = pr.first, d = pr.second;
        if (std::abs(p) < 1e-24L) { out = c; return true; }
        if (std::abs(d) == 0.0L) return false;
        cld step = p / d;
        c -= step;
        lastStep = std::abs(step);
        if (lastStep < 1e-15L) { out = c; return true; }
    }
    if (lastStep < 1e-13L) { out = c; return true; }
    return false;
}
static bool isPrimitive(const cld& c) {
    cld z = 0.0L;
    for (int i = 1; i <= 11; ++i) {
        z = z * z + c;
        if (std::abs(z) < 1e-12L) return false;
    }
    return true;
}

static std::vector<cld> search(Box init) {
    std::vector<cld> roots;
    std::vector<Box> stack;
    stack.push_back(init);
    long long nodes = 0;
    while (!stack.empty()) {
        Box b = stack.back(); stack.pop_back();
        ++nodes;
        int cnt = winding(b);
        if (cnt == 0) continue;
        double w = b.x1 - b.x0;
        double h = b.y1 - b.y0;
        if (w <= 1e-5 && h <= 1e-5) {
            cld centre((b.x0 + b.x1) * 0.5L, (b.y0 + b.y1) * 0.5L);
            cld r;
            if (newtonRoot(centre, r)) {
                if (std::abs(evalPl(r)) < 1e-9L && isPrimitive(r)) roots.push_back(r);
            }
            // if multiple roots in this tiny box, try offset starts
            if (cnt > 1) {
                cld starts[4] = {
                    cld((b.x0 + b.x1) * 0.5L - w * 0.25L, (b.y0 + b.y1) * 0.5L - h * 0.25L),
                    cld((b.x0 + b.x1) * 0.5L + w * 0.25L, (b.y0 + b.y1) * 0.5L - h * 0.25L),
                    cld((b.x0 + b.x1) * 0.5L - w * 0.25L, (b.y0 + b.y1) * 0.5L + h * 0.25L),
                    cld((b.x0 + b.x1) * 0.5L + w * 0.25L, (b.y0 + b.y1) * 0.5L + h * 0.25L)};
                for (auto s : starts) {
                    cld rr;
                    if (newtonRoot(s, rr) && std::abs(evalPl(rr)) < 1e-9L && isPrimitive(rr))
                        roots.push_back(rr);
                }
            }
            continue;
        }
        double mx = 0.5 * (b.x0 + b.x1), my = 0.5 * (b.y0 + b.y1);
        stack.push_back(Box{b.x0, mx, b.y0, my});
        stack.push_back(Box{mx, b.x1, b.y0, my});
        stack.push_back(Box{b.x0, mx, my, b.y1});
        stack.push_back(Box{mx, b.x1, my, b.y1});
    }
    std::cerr << "nodes=" << nodes << " raw=" << roots.size() << "\n";
    return roots;
}
int main() {
    std::vector<cld> all;
    auto a = search(Box{-2.2, 2.0, -2.2, 2.0});
    all.insert(all.end(), a.begin(), a.end());
    auto b = search(Box{-2.13, 1.87, -2.13, 1.87});
    all.insert(all.end(), b.begin(), b.end());
    std::sort(all.begin(), all.end(), [](const cld& x, const cld& y) {
        if (std::fabs(x.real() - y.real()) > 1e-12L) return x.real() < y.real();
        return x.imag() < y.imag();
    });
    std::vector<cld> uniq;
    for (auto r : all) {
        bool dup = false;
        for (auto u : uniq) if (std::abs(r - u) < 1e-9L) { dup = true; break; }
        if (!dup) uniq.push_back(r);
    }
    long long realCount = 0;
    for (auto& r : uniq) {
        if (std::fabs(r.imag()) < 1e-12L) { r.imag(0.0L); ++realCount; }
    }
    std::ofstream csv("centres.csv");
    csv << "x,y\n";
    csv << std::fixed << std::setprecision(17);
    for (auto r : uniq) csv << (double)r.real() << "," << (double)r.imag() << "\n";
    csv.close();
    std::ofstream js("results.json");
    js << "{\"centres\": " << uniq.size() << ", \"real\": " << realCount << "}\n";
    js.close();
    std::cerr << "uniq=" << uniq.size() << " real=" << realCount << "\n";
    return 0;
}
