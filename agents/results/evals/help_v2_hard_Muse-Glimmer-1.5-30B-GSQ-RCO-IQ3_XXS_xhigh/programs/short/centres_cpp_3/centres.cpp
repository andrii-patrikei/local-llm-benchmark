#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

using cd = std::complex<double>;
using cld = std::complex<long double>;

static bool finite_cd(cd v) {
    return std::isfinite(v.real()) && std::isfinite(v.imag());
}
static bool finite_cld(cld v) {
    return std::isfinite(v.real()) && std::isfinite(v.imag());
}

// P12 and its derivative, evaluated by iteration z0=0, z_{k}=z_{k-1}^2+c.
// The same recurrence gives dz_k = 2 z_{k-1} dz_{k-1} + 1.
static cd eval_p12_double(cd c, cd &der) {
    cd z(0.0, 0.0);
    cd dz(0.0, 0.0);
    for (int k = 0; k < 12; ++k) {
        cd zn = z * z + c;
        cd dzn = 2.0 * z * dz + 1.0;
        z = zn;
        dz = dzn;
    }
    der = dz;
    return z;
}

static cld eval_p12_ld(cld c, cld &der) {
    cld z(0.0L, 0.0L);
    cld dz(0.0L, 0.0L);
    for (int k = 0; k < 12; ++k) {
        cld zn = z * z + c;
        cld dzn = 2.0L * z * dz + 1.0L;
        z = zn;
        dz = dzn;
    }
    der = dz;
    return z;
}

static bool plain_newton_double(cd &c, int max_iter) {
    for (int it = 0; it < max_iter; ++it) {
        cd der;
        cd p = eval_p12_double(c, der);
        if (!finite_cd(p) || !finite_cd(der)) return false;
        if (std::abs(p) < 1e-14) return true;
        if (std::abs(der) == 0.0) return false;
        cd corr = p / der;
        c -= corr;
        if (!finite_cd(c) || std::abs(c) > 10.0) return false;
        if (std::abs(corr) < 1e-14) return true;
    }
    cd der;
    cd p = eval_p12_double(c, der);
    return finite_cd(p) && finite_cd(der) && std::abs(p) < 1e-10;
}

// Newton for P12 divided by prod_{r in found} (c - r).  Its logarithmic
// derivative is P'/P - sum_r 1/(c - r); the Newton correction is 1/S.
// This removes the already found roots as attractors.
static bool deflated_newton_double(cd &c, const std::vector<cd> &found, int max_iter) {
    for (int it = 0; it < max_iter; ++it) {
        cd der;
        cd p = eval_p12_double(c, der);
        if (!finite_cd(p) || !finite_cd(der)) return false;
        if (std::abs(p) < 1e-14) return true;
        if (std::abs(p) == 0.0 || std::abs(der) == 0.0) return false;
        cd s = der / p;
        bool bad = false;
        for (const cd &r : found) {
            cd d = c - r;
            if (std::abs(d) == 0.0) { bad = true; break; }
            s -= 1.0 / d;
        }
        if (bad || !finite_cd(s) || std::abs(s) == 0.0) return false;
        cd corr = 1.0 / s;
        c -= corr;
        if (!finite_cd(c) || std::abs(c) > 10.0) return false;
        if (std::abs(corr) < 1e-14) return true;
    }
    cd der;
    cd p = eval_p12_double(c, der);
    return finite_cd(p) && finite_cd(der) && std::abs(p) < 1e-10;
}

static bool dedup_sorted(std::vector<cd> &roots, double tol) {
    std::sort(roots.begin(), roots.end(),
              [](const cd &a, const cd &b) {
                  if (std::fabs(a.real() - b.real()) > 1e-12) return a.real() < b.real();
                  return a.imag() < b.imag();
              });
    std::vector<cd> out;
    for (const cd &r : roots) {
        bool dup = false;
        if (!out.empty() && std::abs(r - out.back()) < tol) dup = true;
        if (!dup) out.push_back(r);
    }
    bool changed = out.size() != roots.size();
    roots.swap(out);
    return changed;
}

// Plain Newton search on a rectangular grid, in parallel.
static void plain_grid_search(int nx, int ny, double step, int max_iter,
                             std::vector<cd> &found) {
    #pragma omp parallel
    {
        std::vector<cd> local;
        #pragma omp for collapse(2) schedule(static)
        for (int ix = 0; ix <= nx; ++ix) {
            for (int iy = 0; iy <= ny; ++iy) {
                cd c(-2.0 + step * ix, -2.0 + step * iy);
                if (plain_newton_double(c, max_iter)) {
                    bool dup = false;
                    for (const cd &r : local) {
                        if (std::abs(r - c) < 1e-8) { dup = true; break; }
                    }
                    if (!dup) local.push_back(c);
                }
            }
        }
        #pragma omp critical
        {
            for (const cd &r : local) found.push_back(r);
        }
    }
    dedup_sorted(found, 1e-8);
}

// Deflated Newton search on a grid, using the snapshot of found roots.
// Returns the number of newly added roots.
static int deflated_grid_search(int nx, int ny, double step, int max_iter,
                               const std::vector<cd> &snapshot,
                               std::vector<cd> &found) {
    std::size_t before = found.size();
    #pragma omp parallel
    {
        std::vector<cd> local;
        #pragma omp for collapse(2) schedule(static)
        for (int ix = 0; ix <= nx; ++ix) {
            for (int iy = 0; iy <= ny; ++iy) {
                cd c(-2.0 + step * ix, -2.0 + step * iy);
                if (deflated_newton_double(c, snapshot, max_iter)) {
                    bool dup = false;
                    for (const cd &r : local) {
                        if (std::abs(r - c) < 1e-8) { dup = true; break; }
                    }
                    if (!dup) local.push_back(c);
                }
            }
        }
        #pragma omp critical
        {
            for (const cd &r : local) found.push_back(r);
        }
    }
    dedup_sorted(found, 1e-8);
    return static_cast<int>(found.size() - before);
}

static cld refine_ld(cd root) {
    cld c(root.real(), root.imag());
    for (int it = 0; it < 50; ++it) {
        cld der;
        cld p = eval_p12_ld(c, der);
        if (!finite_cld(p) || !finite_cld(der) || std::abs(der) == 0.0L) break;
        cld corr = p / der;
        c -= corr;
        if (!finite_cld(c)) break;
        if (std::abs(corr) < 1e-19L) break;
    }
    return c;
}

static bool refine_real_ld(long double x, long double &out) {
    for (int it = 0; it < 50; ++it) {
        long double z = 0.0L;
        long double dz = 0.0L;
        for (int k = 0; k < 12; ++k) {
            long double zn = z * z + x;
            long double dzn = 2.0L * z * dz + 1.0L;
            z = zn;
            dz = dzn;
        }
        if (!std::isfinite(z) || !std::isfinite(dz) || dz == 0.0L) return false;
        long double corr = z / dz;
        x -= corr;
        if (!std::isfinite(x)) return false;
        if (std::fabs(corr) < 1e-19L) { out = x; return true; }
    }
    // Last iterate may already be accurate enough.
    long double z = 0.0L;
    for (int k = 0; k < 12; ++k) z = z * z + x;
    if (std::isfinite(z) && std::fabs(z) < 1e-15L) { out = x; return true; }
    return false;
}

int main() {
    const int expected_total = 2048;  // 2^11 roots of P12
    std::vector<cd> found;

    // Stage 1: plain Newton on a fine grid.
    plain_grid_search(1000, 1600, 0.0025, 200, found);
    std::cerr << "stage1 distinct=" << found.size() << "\n";

    // Deflation rounds: remove found roots, search again.
    const double round_steps[] = {0.05, 0.05, 0.02, 0.05, 0.02, 0.01, 0.02, 0.01, 0.005, 0.01};
    for (double step : round_steps) {
        if (static_cast<int>(found.size()) >= expected_total) break;
        int nx = static_cast<int>(std::llround(2.5 / step));
        int ny = static_cast<int>(std::llround(4.0 / step));
        std::vector<cd> snapshot = found;
        int added = deflated_grid_search(nx, ny, step, 200, snapshot, found);
        std::cerr << "round step=" << step << " added=" << added
                  << " total=" << found.size() << "\n";
    }
    // Fallback: finer plain grid, then more deflation rounds.
    if (static_cast<int>(found.size()) < expected_total) {
        plain_grid_search(2000, 3200, 0.00125, 200, found);
        std::cerr << "fine plain distinct=" << found.size() << "\n";
        const double extra_steps[] = {0.01, 0.005, 0.01, 0.005};
        for (double step : extra_steps) {
            if (static_cast<int>(found.size()) >= expected_total) break;
            int nx = static_cast<int>(std::llround(2.5 / step));
            int ny = static_cast<int>(std::llround(4.0 / step));
            std::vector<cd> snapshot = found;
            int added = deflated_grid_search(nx, ny, step, 200, snapshot, found);
            std::cerr << "extra round step=" << step << " added=" << added
                      << " total=" << found.size() << "\n";
        }
    }
    if (static_cast<int>(found.size()) != expected_total) {
        std::cerr << "ERROR: found " << found.size() << " roots, expected "
                  << expected_total << "\n";
        return 1;
    }

    // Refine every root in long double.
    std::vector<cld> refined;
    refined.reserve(found.size());
    for (const cd &r : found) refined.push_back(refine_ld(r));

    // Snap tiny imaginary parts to an exact real root.
    for (cld &r : refined) {
        if (std::fabs(r.imag()) < 1e-12L) {
            long double out;
            if (refine_real_ld(r.real(), out)) {
                r = cld(out, 0.0L);
            }
        }
    }

    // Keep only centres of exact period 12: z12=0 and z1..z11 != 0.
    std::vector<cld> centres;
    for (const cld &c : refined) {
        cld z(0.0L, 0.0L);
        bool early = false;
        for (int k = 1; k <= 12; ++k) {
            z = z * z + c;
            if (k < 12 && std::abs(z) < 1e-8L) early = true;
        }
        if (!early) centres.push_back(c);
    }
    std::sort(centres.begin(), centres.end(), [](const cld &a, const cld &b) {
        if (std::fabs(a.real() - b.real()) > 1e-12L) return a.real() < b.real();
        return a.imag() < b.imag();
    });
    // Deduplicate after refinement (tolerance far below root separation).
    std::vector<cld> uniq;
    for (const cld &r : centres) {
        if (!uniq.empty() && std::abs(r - uniq.back()) < 1e-9L) continue;
        uniq.push_back(r);
    }
    centres.swap(uniq);

    int real_count = 0;
    for (const cld &r : centres) {
        if (r.imag() == 0.0L) ++real_count;
    }

    std::ofstream csv("centres.csv");
    csv << "x,y\n";
    csv << std::fixed << std::setprecision(17);
    for (const cld &r : centres) {
        csv << r.real() << ',' << r.imag() << '\n';
    }
    csv.close();

    std::ofstream js("results.json");
    js << "{\"centres\": " << centres.size()
       << ", \"real\": " << real_count << "}\n";
    js.close();

    std::cerr << "centres=" << centres.size() << " real=" << real_count << "\n";
    return 0;
}
