#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <vector>

using Cd = std::complex<long double>;

struct Box {
    double x1;
    double x2;
    double y1;
    double y2;
};

// Disc enclosure for the iterates z_k over a box of c values.
// Returns true if a root of f_N cannot be ruled out.
bool may_contain_root(const Box& b, int n) {
    const double ccx = (b.x1 + b.x2) * 0.5;
    const double ccy = (b.y1 + b.y2) * 0.5;
    const double rc = std::hypot((b.x2 - b.x1) * 0.5, (b.y2 - b.y1) * 0.5);
    double cmax = 0.0;
    for (double x : {b.x1, b.x2}) {
        for (double y : {b.y1, b.y2}) {
            cmax = std::max(cmax, std::hypot(x, y));
        }
    }
    const double thresh = std::max(2.0, cmax);
    double zx = 0.0;
    double zy = 0.0;
    double r = 0.0;
    for (int k = 1; k <= n; ++k) {
        const double nx = zx * zx - zy * zy + ccx;
        const double ny = 2.0 * zx * zy + ccy;
        const double nr = r * (2.0 * std::hypot(zx, zy) + r) + rc;
        zx = nx;
        zy = ny;
        r = nr;
        if (!std::isfinite(zx) || !std::isfinite(zy) || !std::isfinite(r) || r > 1e6) {
            return true; // Uncertain; keep the box.
        }
        const double minmod = std::hypot(zx, zy) - r;
        if (k < n && minmod > thresh) {
            return false; // All orbits escape; z_n cannot be 0.
        }
        if (k == n && minmod > 0.0) {
            return false; // 0 is outside the disc enclosure of z_n.
        }
    }
    return true;
}

std::pair<Cd, Cd> f_and_der(Cd c, int n) {
    Cd z(0.0L, 0.0L);
    Cd d(0.0L, 0.0L);
    for (int k = 0; k < n; ++k) {
        d = 2.0L * z * d + 1.0L;
        z = z * z + c;
    }
    return {z, d};
}

bool newton_complex(Cd c, int n, Cd& out) {
    for (int it = 0; it < 100; ++it) {
        const std::pair<Cd, Cd> fd = f_and_der(c, n);
        if (std::abs(fd.first) < 1e-18L) {
            out = c;
            return true;
        }
        if (std::abs(fd.second) < 1e-30L) {
            return false;
        }
        const Cd step = fd.first / fd.second;
        if (!std::isfinite(step.real()) || !std::isfinite(step.imag())) {
            return false;
        }
        c -= step;
        if (std::abs(c) > 3.0L) {
            return false;
        }
        if (std::abs(step) < 1e-19L) {
            const std::pair<Cd, Cd> fd2 = f_and_der(c, n);
            if (std::abs(fd2.first) < 1e-14L) {
                out = c;
                return true;
            }
        }
    }
    const std::pair<Cd, Cd> fd = f_and_der(c, n);
    if (std::abs(fd.first) < 1e-13L) {
        out = c;
        return true;
    }
    return false;
}

bool newton_real(long double x, int n, long double& out) {
    for (int it = 0; it < 100; ++it) {
        long double z = 0.0L;
        long double d = 0.0L;
        for (int k = 0; k < n; ++k) {
            d = 2.0L * z * d + 1.0L;
            z = z * z + x;
        }
        if (std::abs(z) < 1e-18L) {
            out = x;
            return true;
        }
        if (std::abs(d) < 1e-30L) {
            return false;
        }
        const long double step = z / d;
        if (!std::isfinite(step)) {
            return false;
        }
        x -= step;
        if (std::abs(x) > 3.0L) {
            return false;
        }
        if (std::abs(step) < 1e-19L) {
            long double z2 = 0.0L;
            long double d2 = 0.0L;
            for (int k = 0; k < n; ++k) {
                d2 = 2.0L * z2 * d2 + 1.0L;
                z2 = z2 * z2 + x;
            }
            if (std::abs(z2) < 1e-14L) {
                out = x;
                return true;
            }
        }
    }
    long double z = 0.0L;
    long double d = 0.0L;
    for (int k = 0; k < n; ++k) {
        d = 2.0L * z * d + 1.0L;
        z = z * z + x;
    }
    if (std::abs(z) < 1e-13L) {
        out = x;
        return true;
    }
    return false;
}

bool is_primitive(Cd c, int n) {
    Cd z(0.0L, 0.0L);
    for (int k = 1; k < n; ++k) {
        z = z * z + c;
        if (std::abs(z) < 1e-12L) {
            return false;
        }
    }
    return true;
}

int main() {
    const int n = 12;
    const double leaf_width = 5e-7;

    std::vector<Box> cur;
    cur.push_back(Box{-2.0, 2.0, -2.0, 2.0});
    std::vector<Cd> roots;

    while (!cur.empty()) {
        std::vector<Box> next;
#pragma omp parallel
        {
            std::vector<Box> local_next;
            std::vector<Cd> local_roots;
#pragma omp for schedule(dynamic, 16)
            for (std::size_t i = 0; i < cur.size(); ++i) {
                const Box b = cur[i];
                if (!may_contain_root(b, n)) {
                    continue;
                }
                const double w = b.x2 - b.x1;
                if (w <= leaf_width) {
                    const double cx = (b.x1 + b.x2) * 0.5;
                    const double cy = (b.y1 + b.y2) * 0.5;
                    const double off = w * 0.25;
                    const Cd starts[5] = {
                        Cd(cx, cy),
                        Cd(cx - off, cy - off),
                        Cd(cx + off, cy - off),
                        Cd(cx - off, cy + off),
                        Cd(cx + off, cy + off)};
                    for (const Cd& start : starts) {
                        Cd out;
                        if (newton_complex(start, n, out) && is_primitive(out, n)) {
                            local_roots.push_back(out);
                        }
                    }
                } else {
                    const double xm = (b.x1 + b.x2) * 0.5;
                    const double ym = (b.y1 + b.y2) * 0.5;
                    local_next.push_back(Box{b.x1, xm, b.y1, ym});
                    local_next.push_back(Box{xm, b.x2, b.y1, ym});
                    local_next.push_back(Box{b.x1, xm, ym, b.y2});
                    local_next.push_back(Box{xm, b.x2, ym, b.y2});
                }
            }
#pragma omp critical
            {
                next.insert(next.end(), local_next.begin(), local_next.end());
                roots.insert(roots.end(), local_roots.begin(), local_roots.end());
            }
        }
        cur.swap(next);
    }

    std::sort(roots.begin(), roots.end(), [](const Cd& a, const Cd& b) {
        if (a.real() != b.real()) {
            return a.real() < b.real();
        }
        return a.imag() < b.imag();
    });

    std::vector<Cd> uniq;
    for (const Cd& r : roots) {
        bool dup = false;
        for (const Cd& u : uniq) {
            if (std::abs(r - u) < 1e-9L) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            uniq.push_back(r);
        }
    }

    // Snap roots that lie on the real axis to y = 0 exactly.
    std::vector<Cd> centres;
    centres.reserve(uniq.size());
    int real_count = 0;
    for (const Cd& r : uniq) {
        Cd c = r;
        if (std::abs(r.imag()) < 1e-10L) {
            long double refined;
            if (newton_real(r.real(), n, refined) &&
                std::abs(refined - r.real()) < 1e-9L) {
                c = Cd(refined, 0.0L);
            }
        }
        if (c.imag() == 0.0L) {
            ++real_count;
        }
        centres.push_back(c);
    }

    std::ofstream csv("centres.csv");
    csv << "x,y\n";
    csv << std::fixed << std::setprecision(17);
    for (const Cd& c : centres) {
        csv << c.real() << ',' << c.imag() << '\n';
    }

    std::ofstream js("results.json");
    js << "{\"centres\": " << centres.size()
       << ", \"real\": " << real_count << "}\n";
    return 0;
}
