#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>
#include <omp.h>

using cd = std::complex<double>;
using cld = std::complex<long double>;

static bool evalF_d(cd c, cd &zout, cd &dout) {
    cd z(0.0, 0.0), d(0.0, 0.0);
    for (int i = 0; i < 12; ++i) {
        cd nd = 2.0 * z * d + 1.0;
        z = z * z + c;
        d = nd;
        if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) return false;
    }
    zout = z; dout = d; return true;
}

static cd newton_d(cd c) {
    for (int it = 0; it < 40; ++it) {
        cd z, d;
        if (!evalF_d(c, z, d)) return cd(0.0, 0.0);
        if (std::abs(z) < 1e-13) return c;
        if (d == cd(0.0, 0.0)) break;
        c -= z / d;
        if (std::abs(c) > 2.5) break;
    }
    cd z, d;
    if (!evalF_d(c, z, d)) return cd(0.0, 0.0);
    return std::abs(z) < 1e-11 ? c : cd(0.0, 0.0);
}

static bool add_unique(std::vector<cd> &v, cd r, double tol) {
    for (auto &q : v) if (std::abs(r - q) < tol) return false;
    v.push_back(r);
    return true;
}

static void evalF_ld(cld c, cld &zout, cld &dout) {
    cld z(0.0L, 0.0L), d(0.0L, 0.0L);
    for (int i = 0; i < 12; ++i) {
        cld nd = 2.0L * z * d + 1.0L;
        z = z * z + c;
        d = nd;
    }
    zout = z; dout = d;
}

static cld polish_ld(cld c) {
    for (int it = 0; it < 60; ++it) {
        cld z, d;
        evalF_ld(c, z, d);
        if (std::abs(z) < 1e-19L) break;
        if (d == cld(0.0L, 0.0L)) break;
        cld step = z / d;
        c -= step;
        if (std::abs(step) < 1e-18L) break;
    }
    return c;
}

// Backward chain for a sign pattern. signs[i] for step from a_{12-i} to a_{11-i}.
// Returns (a1 - c, derivative) or false if a singular step occurs.
static bool branch_G(cd c, const int *signs, cd &gout, cd &gpout) {
    cd v(0.0, 0.0), dv(0.0, 0.0);
    for (int i = 0; i < 11; ++i) {
        cd w = v - c;
        cd sq = std::sqrt(w);
        cd vk = (signs[i] > 0 ? sq : -sq);
        if (vk == cd(0.0, 0.0)) return false;
        dv = (dv - 1.0) / (2.0 * vk);
        v = vk;
    }
    gout = v - c;
    gpout = dv - 1.0;
    return true;
}

static cd newton_branch(cd c0, const int *signs) {
    cd c = c0;
    for (int it = 0; it < 40; ++it) {
        cd g, gp;
        if (!branch_G(c, signs, g, gp)) return cd(0.0, 0.0);
        if (std::abs(g) < 1e-13) return c;
        if (gp == cd(0.0, 0.0)) break;
        c -= g / gp;
        if (std::abs(c) > 2.5) break;
    }
    cd g, gp;
    if (!branch_G(c, signs, g, gp)) return cd(0.0, 0.0);
    return std::abs(g) < 1e-11 ? c : cd(0.0, 0.0);
}

static int period_d(cd c) {
    cd z(0.0, 0.0);
    for (int k = 1; k <= 12; ++k) {
        z = z * z + c;
        if (std::abs(z) < 1e-9) return k;
    }
    return 0;
}

int main() {
    // 1. Grid search.
    const double step = 0.0005;
    const int nx = (int)std::ceil(3.0 / step) + 1;
    const int ny = (int)std::ceil(3.0 / step) + 1;
    std::vector<cd> roots;
    {
        std::vector<std::vector<cd>> local(16);
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            std::vector<cd> my;
            #pragma omp for schedule(dynamic, 16)
            for (int ix = 0; ix < nx; ++ix) {
                double x = -2.0 + ix * step;
                for (int iy = 0; iy < ny; ++iy) {
                    double y = -1.5 + iy * step;
                    cd r = newton_d(cd(x, y));
                    if (r == cd(0.0, 0.0)) continue;
                    add_unique(my, r, 1e-7);
                }
            }
            local[tid] = std::move(my);
        }
        for (auto &v : local) for (auto r : v) add_unique(roots, r, 1e-7);
    }

    // 2. Perturbation rounds around found roots.
    const double radii[] = {0.001, 0.002, 0.003, 0.005, 0.008, 0.012, 0.02, 0.03, 0.05, 0.08, 0.12};
    for (int round = 0; round < 3; ++round) {
        std::vector<cd> base = roots;
        std::vector<cd> extra;
        #pragma omp parallel
        {
            std::vector<cd> my;
            #pragma omp for schedule(dynamic, 4)
            for (size_t i = 0; i < base.size(); ++i) {
                for (double rad : radii) {
                    for (int a = 0; a < 24; ++a) {
                        cd start = base[i] + rad * cd(std::cos(2.0 * M_PI * a / 24.0), std::sin(2.0 * M_PI * a / 24.0));
                        cd r = newton_d(start);
                        if (r == cd(0.0, 0.0)) continue;
                        add_unique(my, r, 1e-7);
                    }
                }
            }
            #pragma omp critical
            { for (auto r : my) add_unique(extra, r, 1e-7); }
        }
        int added = 0;
        for (auto r : extra) if (add_unique(roots, r, 1e-7)) ++added;
        if (added == 0) break;
    }

    // 3. Backward-chain (preimage tree) search, started from lower-period roots.
    std::vector<cd> low;
    for (auto r : roots) {
        int p = period_d(r);
        if (p > 0 && p < 12) low.push_back(r);
    }
    {
        std::vector<cd> extra;
        #pragma omp parallel
        {
            std::vector<cd> my;
            #pragma omp for schedule(dynamic, 8)
            for (int pat = 0; pat < 2048; ++pat) {
                int signs[11];
                for (int i = 0; i < 11; ++i) signs[i] = ((pat >> i) & 1) ? 1 : -1;
                for (cd base : low) {
                    const double eps_vals[] = {1e-7, 1e-6, 1e-5, 1e-4, 1e-3};
                    for (double eps : eps_vals) {
                        for (int a = 0; a < 8; ++a) {
                            cd start = base + eps * cd(std::cos(2.0 * M_PI * a / 8.0), std::sin(2.0 * M_PI * a / 8.0));
                            cd r = newton_branch(start, signs);
                            if (r == cd(0.0, 0.0)) continue;
                            // Verify with the forward iteration.
                            cd z, d;
                            if (!evalF_d(r, z, d)) continue;
                            if (std::abs(z) >= 1e-9) continue;
                            add_unique(my, r, 1e-9);
                        }
                    }
                }
            }
            #pragma omp critical
            { for (auto r : my) add_unique(extra, r, 1e-9); }
        }
        for (auto r : extra) add_unique(roots, r, 1e-9);
    }

    // 4. Polish every candidate in long double and keep period-12 roots.
    std::vector<cld> out;
    for (auto r : roots) {
        cld p = polish_ld(cld(r.real(), r.imag()));
        cld z(0.0L, 0.0L);
        int per = 0;
        for (int k = 1; k <= 12; ++k) {
            z = z * z + p;
            if (std::abs(z) < 1e-12L) { per = k; break; }
        }
        if (per != 12) continue;
        // Real-axis test: if the imaginary part is tiny, check the real root.
        if (std::abs(p.imag()) < 1e-11L) {
            // Real Newton from the real part.
            long double x = p.real();
            for (int it = 0; it < 60; ++it) {
                long double zr = 0.0L, dr = 0.0L;
                for (int i = 0; i < 12; ++i) {
                    long double nd = 2.0L * zr * dr + 1.0L;
                    zr = zr * zr + x;
                    dr = nd;
                }
                if (std::abs(zr) < 1e-19L) break;
                if (dr == 0.0L) break;
                long double stepv = zr / dr;
                x -= stepv;
                if (std::abs(stepv) < 1e-18L) break;
            }
            long double zr = 0.0L;
            for (int i = 0; i < 12; ++i) zr = zr * zr + x;
            if (std::abs(zr) < 1e-12L) {
                // Confirm period 12 on the real line.
                long double zz = 0.0L; int pr = 0;
                for (int k = 1; k <= 12; ++k) { zz = zz * zz + x; if (std::abs(zz) < 1e-12L) { pr = k; break; } }
                if (pr == 12) p = cld(x, 0.0L);
            }
        }
        bool dup = false;
        for (auto &q : out) if (std::abs(p - q) < 1e-10L) { dup = true; break; }
        if (!dup) out.push_back(p);
    }

    std::sort(out.begin(), out.end(), [](const cld &a, const cld &b) {
        if (std::abs(a.real() - b.real()) > 1e-15L) return a.real() < b.real();
        return a.imag() < b.imag();
    });

    int real_count = 0;
    for (auto &p : out) if (p.imag() == 0.0L) ++real_count;

    std::ofstream csv("centres.csv");
    csv << "x,y\n";
    csv << std::fixed << std::setprecision(17);
    for (auto &p : out) {
        long double y = (p.imag() == 0.0L) ? 0.0L : p.imag();
        csv << p.real() << "," << y << "\n";
    }
    csv.close();

    std::ofstream js("results.json");
    js << "{\"centres\": " << out.size() << ", \"real\": " << real_count << "}\n";
    js.close();
    return 0;
}
