#include <complex>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <string>

using cd = std::complex<long double>;

const long double PI = acosl(-1.0L);

void evalP(cd c, cd &f, cd &df) {
    cd z = 0, dz = 0;
    for (int n = 1; n <= 12; ++n) {
        dz = 2.0L * z * dz + 1.0L;
        z = z * z + c;
    }
    f = z;
    df = dz;
}

void evalOnly(cd c, cd &f) {
    cd z = 0;
    for (int n = 1; n <= 12; ++n) z = z * z + c;
    f = z;
}

bool newton(cd start, cd &out) {
    cd c = start;
    for (int it = 0; it < 80; ++it) {
        cd f, df;
        evalP(c, f, df);
        if (std::abs(f) < 1e-18L) {
            out = c;
            return true;
        }
        if (std::abs(df) == 0) return false;
        cd step = f / df;
        c -= step;
        if (std::abs(step) < 1e-15L) {
            cd f2, df2;
            evalP(c, f2, df2);
            if (std::abs(f2) < 1e-12L) {
                out = c;
                return true;
            }
        }
        if (std::abs(c) > 10.0L) return false;
    }
    cd f, df;
    evalP(c, f, df);
    if (std::abs(f) < 1e-12L) {
        out = c;
        return true;
    }
    return false;
}

struct Rect {
    long double x0, x1, y0, y1;
};

long double angleBetween(cd a, cd b) {
    long double cross = a.real() * b.imag() - a.imag() * b.real();
    long double dot = a.real() * b.real() + a.imag() * b.imag();
    return atan2l(cross, dot);
}

void processEdge(cd a, cd b, cd pa, cd pb, long double &total) {
    long double len = std::abs(b - a);
    long double delta = angleBetween(pa, pb);
    if (len <= 0.00001L && std::abs(delta) < 0.2L) {
        total += delta;
        return;
    }
    if (len < 1e-7L) {
        total += delta;
        return;
    }
    cd m = (a + b) * 0.5L;
    cd pm;
    evalOnly(m, pm);
    processEdge(a, m, pa, pm, total);
    processEdge(m, b, pm, pb, total);
}

int winding(const Rect &r) {
    cd corners[4] = {cd(r.x0, r.y0), cd(r.x1, r.y0), cd(r.x1, r.y1), cd(r.x0, r.y1)};
    cd vals[4];
    for (int i = 0; i < 4; ++i) evalOnly(corners[i], vals[i]);
    long double total = 0;
    for (int i = 0; i < 4; ++i) {
        int j = (i + 1) % 4;
        processEdge(corners[i], corners[j], vals[i], vals[j], total);
    }
    return (int)llround(total / (2.0L * PI));
}

bool primitive(cd c) {
    cd z = 0;
    for (int k = 1; k <= 12; ++k) {
        z = z * z + c;
        if (k < 12 && std::abs(z) < 1e-9L) return false;
    }
    cd f;
    evalOnly(c, f);
    return std::abs(f) < 1e-10L;
}

void splitRect(const Rect &r, std::vector<Rect> &stack) {
    long double mx = (r.x0 + r.x1) * 0.5L;
    long double my = (r.y0 + r.y1) * 0.5L;
    stack.push_back({r.x0, mx, r.y0, my});
    stack.push_back({mx, r.x1, r.y0, my});
    stack.push_back({r.x0, mx, my, r.y1});
    stack.push_back({mx, r.x1, my, r.y1});
}

int main() {
    Rect root{-2.2L, 2.1L, -2.1L, 2.2L};
    std::vector<Rect> stack;
    stack.push_back(root);
    std::vector<cd> allRoots;

    while (!stack.empty()) {
        Rect r = stack.back();
        stack.pop_back();
        int cnt = winding(r);
        if (cnt == 0) continue;
        long double w = std::max(r.x1 - r.x0, r.y1 - r.y0);
        if (cnt == 1 && w < 1e-4L) {
            std::vector<cd> seeds = {
                cd((r.x0 + r.x1) * 0.5L, (r.y0 + r.y1) * 0.5L),
                cd(r.x0 + 0.25L * (r.x1 - r.x0), r.y0 + 0.25L * (r.y1 - r.y0)),
                cd(r.x0 + 0.75L * (r.x1 - r.x0), r.y0 + 0.75L * (r.y1 - r.y0)),
                cd(r.x0 + 0.25L * (r.x1 - r.x0), r.y0 + 0.75L * (r.y1 - r.y0)),
                cd(r.x0 + 0.75L * (r.x1 - r.x0), r.y0 + 0.25L * (r.y1 - r.y0))
            };
            cd out;
            bool ok = false;
            for (auto &s : seeds) {
                if (newton(s, out)) {
                    ok = true;
                    break;
                }
            }
            if (ok && out.real() >= r.x0 - 1e-6L && out.real() <= r.x1 + 1e-6L &&
                out.imag() >= r.y0 - 1e-6L && out.imag() <= r.y1 + 1e-6L) {
                allRoots.push_back(out);
            } else if (w >= 1e-7L) {
                splitRect(r, stack);
            }
            continue;
        }
        if (w < 1e-7L) continue;
        splitRect(r, stack);
    }

    // Deduplicate all roots found.
    std::vector<cd> uniq;
    for (auto &c : allRoots) {
        bool dup = false;
        for (auto &r : uniq) {
            if (std::abs(r - c) < 1e-9L) {
                dup = true;
                break;
            }
        }
        if (!dup) uniq.push_back(c);
    }

    std::vector<cd> centres;
    for (auto &c : uniq) {
        cd polished;
        if (!newton(c, polished)) continue;
        if (!primitive(polished)) continue;
        if (std::abs(polished.imag()) < 1e-12L) polished.imag(0.0L);
        bool dup = false;
        for (auto &r : centres) {
            if (std::abs(r - polished) < 1e-9L) {
                dup = true;
                break;
            }
        }
        if (!dup) centres.push_back(polished);
    }

    std::sort(centres.begin(), centres.end(), [](const cd &a, const cd &b) {
        if (std::abs(a.real() - b.real()) > 1e-12L) return a.real() < b.real();
        return a.imag() < b.imag();
    });

    int realCount = 0;
    for (auto &c : centres) {
        if (c.imag() == 0.0L) ++realCount;
    }

    {
        std::ofstream out("centres.csv");
        out << "x,y\n";
        out << std::fixed << std::setprecision(17);
        for (auto &c : centres) {
            out << c.real() << ',' << c.imag() << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"centres\": " << centres.size() << ", \"real\": " << realCount << "}\n";
    }
    return 0;
}
