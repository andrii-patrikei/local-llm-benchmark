#include <complex>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>
#include <algorithm>
#include <omp.h>

using cd = std::complex<double>;

bool bounded12(cd c) {
    cd z(0.0, 0.0);
    for (int i = 0; i < 12; ++i) {
        z = z * z + c;
        if (std::abs(z) > 2.0) return false;
    }
    return true;
}

bool newton_system(cd c0, cd &out) {
    cd z[12];
    z[0] = cd(0.0, 0.0);
    for (int i = 1; i < 12; ++i) z[i] = z[i - 1] * z[i - 1] + c0;
    cd c = c0;
    for (int it = 0; it < 30; ++it) {
        cd F[12];
        F[0] = z[1] - c;
        for (int i = 1; i < 11; ++i) F[i] = z[i + 1] - z[i] * z[i] - c;
        F[11] = -z[11] * z[11] - c;
        double mx = 0.0;
        for (int i = 0; i < 12; ++i) mx = std::max(mx, std::abs(F[i]));
        if (mx < 1e-14) { out = c; return true; }
        for (int i = 0; i < 12; ++i) if (std::abs(z[i]) > 5.0) return false;
        cd A[11], B[11];
        A[0] = -F[0]; B[0] = cd(1.0, 0.0);
        for (int i = 1; i < 11; ++i) {
            A[i] = -F[i] + 2.0 * z[i] * A[i - 1];
            B[i] = 2.0 * z[i] * B[i - 1] + cd(1.0, 0.0);
        }
        cd denom = -2.0 * z[11] * B[10] - cd(1.0, 0.0);
        if (std::abs(denom) < 1e-14) return false;
        cd dc = (-F[11] + 2.0 * z[11] * A[10]) / denom;
        for (int i = 0; i < 11; ++i) z[i + 1] += A[i] + B[i] * dc;
        c += dc;
        if (std::abs(c) > 2.5) return false;
    }
    return false;
}

bool polish(cd c, cd &out) {
    for (int it = 0; it < 30; ++it) {
        cd z(0.0, 0.0), d(0.0, 0.0);
        for (int i = 0; i < 12; ++i) {
            d = 2.0 * z * d + cd(1.0, 0.0);
            z = z * z + c;
            if (std::abs(z) > 1e6) return false;
        }
        if (std::abs(z) < 1e-15) { out = c; return true; }
        if (std::abs(d) < 1e-14) return false;
        c -= z / d;
        if (std::abs(c) > 2.5) return false;
    }
    cd z(0.0, 0.0);
    for (int i = 0; i < 12; ++i) z = z * z + c;
    if (std::abs(z) < 1e-12) { out = c; return true; }
    return false;
}

bool period12(cd c) {
    cd z(0.0, 0.0);
    for (int i = 1; i < 12; ++i) {
        z = z * z + c;
        if (std::abs(z) < 1e-8) return false;
    }
    z = z * z + c;
    return std::abs(z) < 1e-9;
}

bool polish_real(double x, double &out) {
    for (int it = 0; it < 30; ++it) {
        double z = 0.0, d = 0.0;
        for (int i = 0; i < 12; ++i) {
            d = 2.0 * z * d + 1.0;
            z = z * z + x;
            if (std::abs(z) > 1e6) return false;
        }
        if (std::abs(z) < 1e-15) { out = x; return true; }
        if (std::abs(d) < 1e-14) return false;
        x -= z / d;
        if (std::abs(x) > 2.5) return false;
    }
    double z = 0.0;
    for (int i = 0; i < 12; ++i) z = z * z + x;
    if (std::abs(z) < 1e-12) { out = x; return true; }
    return false;
}

int main() {
    std::vector<cd> all;
    double step = 0.00025;
    while (true) {
        int m = (int)std::llround(2.0 / step);
        std::vector<cd> found;
        #pragma omp parallel
        {
            std::vector<cd> local;
            #pragma omp for schedule(static)
            for (int ix = -m; ix <= m; ++ix) {
                for (int iy = -m; iy <= m; ++iy) {
                    cd c((double)ix * step, (double)iy * step);
                    if (!bounded12(c)) continue;
                    cd r;
                    if (!newton_system(c, r)) continue;
                    if (!period12(r)) continue;
                    cd p;
                    if (!polish(r, p)) continue;
                    if (!period12(p)) continue;
                    if (std::abs(p.imag()) < 1e-10) {
                        double xr;
                        if (polish_real(p.real(), xr)) p = cd(xr, 0.0);
                    }
                    local.push_back(p);
                }
            }
            #pragma omp critical
            {
                found.insert(found.end(), local.begin(), local.end());
            }
        }
        std::sort(found.begin(), found.end(), [](const cd &a, const cd &b) {
            if (a.real() != b.real()) return a.real() < b.real();
            return a.imag() < b.imag();
        });
        std::vector<cd> uniq;
        for (const cd &v : found) {
            if (uniq.empty() || std::abs(v - uniq.back()) > 1e-8) uniq.push_back(v);
            else if (std::abs(v - uniq.back()) > 1e-8) uniq.push_back(v);
        }
        std::sort(uniq.begin(), uniq.end(), [](const cd &a, const cd &b) {
            if (a.real() != b.real()) return a.real() < b.real();
            return a.imag() < b.imag();
        });
        std::vector<cd> merged = all;
        merged.insert(merged.end(), uniq.begin(), uniq.end());
        std::sort(merged.begin(), merged.end(), [](const cd &a, const cd &b) {
            if (a.real() != b.real()) return a.real() < b.real();
            return a.imag() < b.imag();
        });
        std::vector<cd> dedup;
        for (const cd &v : merged) {
            bool dup = false;
            for (int k = (int)dedup.size() - 1; k >= 0; --k) {
                if (v.real() - dedup[k].real() > 1e-8) break;
                if (std::abs(v - dedup[k]) <= 1e-8) { dup = true; break; }
            }
            if (!dup) dedup.push_back(v);
        }
        all = dedup;
        std::cout << "step " << step << " found_raw " << found.size() << " uniq " << uniq.size() << " merged " << merged.size() << " dedup " << dedup.size() << " total " << all.size() << "\n";
        if ((int)all.size() >= 2010) break;
        step *= 0.5;
        if (step < 1e-4) break;
    }
    std::sort(all.begin(), all.end(), [](const cd &a, const cd &b) {
        if (a.real() != b.real()) return a.real() < b.real();
        return a.imag() < b.imag();
    });
    int realcnt = 0;
    for (const cd &v : all) if (v.imag() == 0.0) ++realcnt;
    std::ofstream out("centres.csv");
    out << "x,y\n";
    out << std::setprecision(17) << std::fixed;
    for (const cd &v : all) {
        double y = (v.imag() == 0.0) ? 0.0 : v.imag();
        out << v.real() << ',' << y << '\n';
    }
    out.close();
    std::ofstream js("results.json");
    js << "{\"centres\": " << all.size() << ", \"real\": " << realcnt << "}\n";
    js.close();
    return 0;
}
