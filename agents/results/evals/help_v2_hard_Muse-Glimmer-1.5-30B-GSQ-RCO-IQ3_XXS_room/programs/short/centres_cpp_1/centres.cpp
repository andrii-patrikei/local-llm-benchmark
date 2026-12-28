#include <complex>
#include <cmath>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <omp.h>

using cd = std::complex<double>;

static bool evalPattern(double t_re, double t_im, int mask, cd &resid, cd &deriv) {
    cd t(t_re, t_im);
    cd c = -t * t;
    cd x = t;
    cd dx(1.0, 0.0);
    for (int k = 0; k < 10; ++k) {
        double s = ((mask >> k) & 1) ? 1.0 : -1.0;
        cd u = x - c;
        if (u.real() == 0.0 && u.imag() == 0.0) return false;
        cd xn = s * std::sqrt(u);
        if (xn.real() == 0.0 && xn.imag() == 0.0) return false;
        dx = (dx + 2.0 * t) / (2.0 * xn);
        x = xn;
    }
    resid = x - c;
    deriv = dx + 2.0 * t;
    return true;
}

static bool newtonPattern(double t0_re, double t0_im, int mask, cd &out_t) {
    cd t(t0_re, t0_im);
    for (int it = 0; it < 80; ++it) {
        cd resid, deriv;
        if (!evalPattern(t.real(), t.imag(), mask, resid, deriv)) return false;
        if (std::abs(resid) < 1e-13) { out_t = t; return true; }
        if (std::abs(deriv) < 1e-12) return false;
        cd step = resid / deriv;
        t -= step;
        if (std::abs(step) < 1e-14) { out_t = t; return true; }
        if (std::abs(t) > 5.0) return false;
    }
    cd r, d;
    if (evalPattern(t.real(), t.imag(), mask, r, d) && std::abs(r) < 1e-11) { out_t = t; return true; }
    return false;
}

static bool evalScalar(const cd &c, cd &f, cd &df) {
    cd z(0.0, 0.0);
    cd w(0.0, 0.0);
    for (int i = 0; i < 12; ++i) {
        w = 2.0 * z * w + 1.0;
        z = z * z + c;
        if (std::abs(z) > 1e6) return false;
    }
    f = z;
    df = w;
    return true;
}

static bool refineScalar(cd &c) {
    for (int it = 0; it < 30; ++it) {
        cd f, df;
        if (!evalScalar(c, f, df)) return false;
        if (std::abs(f) < 1e-15) return true;
        if (std::abs(df) < 1e-14) return false;
        cd step = f / df;
        c -= step;
        if (std::abs(step) < 1e-14) return true;
        if (std::abs(c) > 5.0) return false;
    }
    cd f, df;
    return evalScalar(c, f, df) && std::abs(f) < 1e-13;
}

static bool refineReal(double &x) {
    double c = x;
    for (int it = 0; it < 50; ++it) {
        double z = 0.0, w = 0.0;
        for (int i = 0; i < 12; ++i) {
            w = 2.0 * z * w + 1.0;
            z = z * z + c;
        }
        if (std::fabs(z) < 1e-15) { x = c; return true; }
        if (std::fabs(w) < 1e-14) return false;
        double step = z / w;
        c -= step;
        if (std::fabs(step) < 1e-14) { x = c; return true; }
        if (std::fabs(c) > 5.0) return false;
    }
    return false;
}

static bool isPrimitive(const cd &c) {
    cd z(0.0, 0.0);
    for (int i = 0; i < 12; ++i) {
        z = z * z + c;
        if (i < 11 && std::abs(z) < 1e-9) return false;
    }
    return std::abs(z) < 1e-8;
}

static unsigned long long splitmix64(unsigned long long &state) {
    state += 0x9e3779b97f4a7c15ULL;
    unsigned long long z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d5496b13aa52d5ULL;
    return z ^ (z >> 31);
}

static std::vector<cd> collectStage(int kind, int param) {
    std::vector<cd> all;
#pragma omp parallel
    {
        std::vector<cd> local;
        unsigned long long rng_state = 0;
#pragma omp for schedule(static)
        for (int mask = 0; mask < 1024; ++mask) {
            std::vector<cd> seen;
            auto tryAdd = [&](double tr, double ti) {
                cd t;
                if (newtonPattern(tr, ti, mask, t)) {
                    cd c = -t * t;
                    if (std::abs(c) <= 2.5) {
                        bool dup = false;
                        for (cd s : seen) if (std::abs(c - s) < 1e-7) dup = true;
                        if (!dup) { seen.push_back(c); local.push_back(c); }
                    }
                }
            };
            if (kind == 0) { // grid, param = number of intervals
                int n = param;
                for (int ix = 0; ix <= n; ++ix) {
                    double tr = -2.0 + 4.0 * ix / n;
                    for (int iy = 0; iy <= n; ++iy) {
                        double ti = -2.0 + 4.0 * iy / n;
                        tryAdd(tr, ti);
                    }
                }
            } else { // random, param = count
                rng_state = 0x123456789ULL + 1000003ULL * (unsigned long long)mask + 9176ULL * (unsigned long long)param;
                for (int trial = 0; trial < param; ++trial) {
                    double tr = -2.0 + 4.0 * ((double)(splitmix64(rng_state) >> 11) / 9007199254740992.0);
                    double ti = -2.0 + 4.0 * ((double)(splitmix64(rng_state) >> 11) / 9007199254740992.0);
                    tryAdd(tr, ti);
                }
            }
        }
#pragma omp critical
        all.insert(all.end(), local.begin(), local.end());
    }
    return all;
}

static std::vector<cd> dedupRefine(std::vector<cd> v) {
    std::sort(v.begin(), v.end(), [](const cd &a, const cd &b) {
        if (a.real() != b.real()) return a.real() < b.real();
        return a.imag() < b.imag();
    });
    std::vector<cd> uniq;
    for (cd c : v) {
        bool dup = false;
        for (int i = (int)uniq.size() - 1; i >= 0; --i) {
            if (c.real() - uniq[i].real() > 1e-7) break;
            if (std::abs(c - uniq[i]) < 1e-7) { dup = true; break; }
        }
        if (!dup) uniq.push_back(c);
    }
    std::vector<cd> out;
    for (cd c : uniq) {
        if (std::abs(c.imag()) < 1e-9) {
            double xr = c.real();
            if (refineReal(xr)) {
                cd cc(xr, 0.0);
                if (isPrimitive(cc)) out.push_back(cc);
            }
        } else if (refineScalar(c) && isPrimitive(c)) {
            out.push_back(c);
        }
    }
    std::sort(out.begin(), out.end(), [](const cd &a, const cd &b) {
        if (a.real() != b.real()) return a.real() < b.real();
        return a.imag() < b.imag();
    });
    // final dedup after refinement
    std::vector<cd> final;
    for (cd c : out) {
        bool dup = false;
        for (int i = 0; i < (int)final.size(); ++i) {
            if (std::abs(c - final[i]) < 1e-9) { dup = true; break; }
        }
        if (!dup) final.push_back(c);
    }
    return final;
}

int main() {
    std::vector<cd> candidates;
    std::vector<cd> roots;
    auto addStage = [&](int kind, int param) {
        std::vector<cd> stage = collectStage(kind, param);
        candidates.insert(candidates.end(), stage.begin(), stage.end());
        roots = dedupRefine(candidates);
        std::printf("stage kind=%d param=%d candidates=%zu roots=%zu\n", kind, param, candidates.size(), roots.size());
        std::fflush(stdout);
        return (int)roots.size();
    };
    addStage(0, 20);
    if ((int)roots.size() < 2010) addStage(0, 40);
    if ((int)roots.size() < 2010) addStage(1, 100);
    if ((int)roots.size() < 2010) addStage(0, 80);
    if ((int)roots.size() < 2010) addStage(1, 300);
    if ((int)roots.size() < 2010) addStage(1, 800);
    if ((int)roots.size() < 2010) addStage(0, 160);
    if ((int)roots.size() < 2010) addStage(1, 2000);

    std::FILE *f = std::fopen("centres.csv", "w");
    std::fprintf(f, "x,y\n");
    int realCount = 0;
    for (cd c : roots) {
        double y = c.imag();
        if (y == 0.0) ++realCount;
        std::fprintf(f, "%.17f,%.17f\n", c.real(), y);
    }
    std::fclose(f);
    std::FILE *j = std::fopen("results.json", "w");
    std::fprintf(j, "{\"centres\": %zu, \"real\": %d}\n", roots.size(), realCount);
    std::fclose(j);
    std::printf("total %zu real %d\n", roots.size(), realCount);
    return 0;
}
