#include <complex>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>
#include <algorithm>
#include <random>
#include <omp.h>

using cd = std::complex<long double>;
using cdd = std::complex<double>;

static cd eval_f_and_deriv(const cd& c, cd& deriv) {
    cd z(0.0L, 0.0L);
    cd d(0.0L, 0.0L);
    for (int n = 1; n <= 12; ++n) {
        d = 2.0L * z * d + 1.0L;
        z = z * z + c;
    }
    deriv = d;
    return z;
}

static cd newton_polish(cd c) {
    for (int it = 0; it < 100; ++it) {
        cd deriv;
        cd f = eval_f_and_deriv(c, deriv);
        if (std::abs(deriv) == 0.0L) break;
        cd delta = f / deriv;
        c -= delta;
        if (std::abs(delta) < 1e-18L) break;
    }
    return c;
}

static bool has_early_zero(const cd& c) {
    cd z(0.0L, 0.0L);
    for (int n = 1; n <= 11; ++n) {
        z = z * z + c;
        if (std::abs(z) < 1e-9L) return true;
    }
    return false;
}

static bool is_dup(const std::vector<cd>& roots, const cd& c) {
    for (const cd& q : roots) {
        if (std::abs(c - q) < 1e-9L) return true;
    }
    return false;
}

int main() {
    std::vector<cd> roots;
    const int trials_per_thread = 2000000;
    std::vector<std::vector<cd>> per_thread(4);
#pragma omp parallel
    {
        int tid = omp_get_thread_num();
        std::mt19937_64 rng(12345ULL + 10007ULL * (unsigned long long)tid);
        std::uniform_real_distribution<long double> ux(-2.0L, 0.25L);
        std::uniform_real_distribution<long double> uy(-1.5L, 1.5L);
        std::vector<cd> local;
        for (int trial = 0; trial < trials_per_thread; ++trial) {
            cd c(ux(rng), uy(rng));
            bool ok = false;
            for (int it = 0; it < 80; ++it) {
                cd deriv;
                cd f = eval_f_and_deriv(c, deriv);
                if (std::abs(deriv) == 0.0L) break;
                cd delta = f / deriv;
                c -= delta;
                if (std::abs(delta) < 1e-16L) { ok = true; break; }
                if (std::abs(c) > 4.0L) break;
            }
            if (!ok) continue;
            cd deriv;
            if (std::abs(eval_f_and_deriv(c, deriv)) > 1e-12L) continue;
            bool dup = false;
            for (const cd& q : local) if (std::abs(c - q) < 1e-9L) { dup = true; break; }
            if (!dup) local.push_back(c);
        }
        per_thread[tid] = std::move(local);
    }
    for (const auto& v : per_thread) {
        for (const cd& c : v) {
            if (!is_dup(roots, c)) roots.push_back(c);
        }
    }
    std::cerr << "stage1 roots: " << roots.size() << "\n";

    // Deflated Newton rounds (logarithmic-derivative deflation, in double).
    for (int round = 0; round < 4; ++round) {
        std::vector<cdd> known;
        for (const cd& c : roots) known.push_back(cdd((double)c.real(), (double)c.imag()));
        std::vector<std::vector<cd>> found_per_thread(4);
#pragma omp parallel
        {
            int tid = omp_get_thread_num();
            std::mt19937_64 rng(987654321ULL + 99991ULL * (unsigned long long)tid + 1000003ULL * (unsigned long long)round);
            std::uniform_real_distribution<double> ux(-2.0, 0.25);
            std::uniform_real_distribution<double> uy(-1.5, 1.5);
            std::vector<cd> local;
            const int trials = 20000;
            for (int trial = 0; trial < trials; ++trial) {
                cdd c(ux(rng), uy(rng));
                bool ok = false;
                for (int it = 0; it < 30; ++it) {
                    cdd z(0.0, 0.0), d(0.0, 0.0);
                    for (int n = 1; n <= 12; ++n) {
                        d = 2.0 * z * d + 1.0;
                        z = z * z + c;
                    }
                    if (std::abs(z) == 0.0 || std::abs(d) == 0.0) break;
                    cdd s(0.0, 0.0);
                    bool bad = false;
                    for (const cdd& r : known) {
                        cdd diff = c - r;
                        if (std::abs(diff) < 1e-12) { bad = true; break; }
                        s += 1.0 / diff;
                    }
                    if (bad) break;
                    cdd ratio = d / z - s;
                    if (std::abs(ratio) == 0.0) break;
                    cdd delta = 1.0 / ratio;
                    c -= delta;
                    if (std::abs(delta) < 1e-12) { ok = true; break; }
                    if (std::abs(c) > 4.0) break;
                }
                if (!ok) continue;
                // Verify with double iteration residual (small relative to scale)
                cdd z(0.0, 0.0), d(0.0, 0.0);
                for (int n = 1; n <= 12; ++n) { d = 2.0 * z * d + 1.0; z = z * z + c; }
                if (std::abs(z) > 1e-10) continue;
                cd polished = newton_polish(cd(c.real(), c.imag()));
                cd d2;
                if (std::abs(eval_f_and_deriv(polished, d2)) > 1e-12L) continue;
                bool dup = false;
                for (const cd& q : local) if (std::abs(polished - q) < 1e-9L) { dup = true; break; }
                if (!dup) local.push_back(polished);
            }
            found_per_thread[tid] = std::move(local);
        }
        int added = 0;
        for (const auto& v : found_per_thread) {
            for (const cd& c : v) {
                if (!is_dup(roots, c)) { roots.push_back(c); ++added; }
            }
        }
        std::cerr << "round " << round << " added " << added << " total " << roots.size() << "\n";
        if (added == 0) break;
    }
    // Deterministic real scan: sign changes of z12(x) on [-2, 0.25], bisection.
    {
        const int N = 40000000;
        const long double a = -2.0L;
        const long double h = 2.25L / N;
        auto f_real = [](long double x) {
            long double z = 0.0L;
            for (int n = 1; n <= 12; ++n) z = z * z + x;
            return z;
        };
        for (int i = 0; i < N; ++i) {
            long double x0 = a + (long double)i * h;
            long double x1 = x0 + h;
            long double f0 = f_real(x0);
            long double f1 = f_real(x1);
            if (f0 * f1 < 0.0L) {
                long double lo = x0, hi = x1;
                for (int it = 0; it < 80; ++it) {
                    long double mid = (lo + hi) * 0.5L;
                    if (f_real(lo) * f_real(mid) <= 0.0L) hi = mid; else lo = mid;
                }
                cd c((lo + hi) * 0.5L, 0.0L);
                if (!is_dup(roots, c)) roots.push_back(c);
            }
        }
    }
    std::cerr << "total roots: " << roots.size() << "\n";

    std::vector<cd> period12;
    for (const cd& c : roots) {
        if (!has_early_zero(c)) period12.push_back(c);
    }
    std::cerr << "period 12: " << period12.size() << "\n";
    std::vector<cd> final_roots;
    for (cd c : period12) {
        if (std::abs(c.imag()) < 1e-10L) {
            long double x = c.real();
            for (int it = 0; it < 100; ++it) {
                long double z = 0.0L, d = 0.0L;
                for (int n = 1; n <= 12; ++n) {
                    d = 2.0L * z * d + 1.0L;
                    z = z * z + x;
                }
                if (d == 0.0L) break;
                long double delta = z / d;
                x -= delta;
                if (std::abs(delta) < 1e-18L) break;
            }
            final_roots.push_back(cd(x, 0.0L));
        } else {
            final_roots.push_back(c);
        }
    }
    std::sort(final_roots.begin(), final_roots.end(),
              [](const cd& a, const cd& b) {
                  if (std::abs(a.real() - b.real()) > 1e-15L) return a.real() < b.real();
                  return a.imag() < b.imag();
              });
    std::vector<cd> uniq;
    for (const cd& c : final_roots) {
        bool dup = false;
        for (const cd& q : uniq) if (std::abs(c - q) < 1e-9L) { dup = true; break; }
        if (!dup) uniq.push_back(c);
    }
    std::ofstream out("centres.csv");
    out << "x,y\n";
    out << std::fixed << std::setprecision(17);
    long long real_count = 0;
    for (const cd& c : uniq) {
        if (c.imag() == 0.0L) ++real_count;
        out << c.real() << "," << c.imag() << "\n";
    }
    out.close();
    std::ofstream js("results.json");
    js << "{\"centres\": " << uniq.size() << ", \"real\": " << real_count << "}\n";
    js.close();
    return 0;
}
