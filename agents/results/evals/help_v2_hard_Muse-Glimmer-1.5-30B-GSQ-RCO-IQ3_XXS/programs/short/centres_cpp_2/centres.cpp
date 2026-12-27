#include <complex>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>
#include <algorithm>
#include <omp.h>

using cd = std::complex<double>;
using cld = std::complex<long double>;

// Returns a complex number with the same argument as z12(c) (magnitude
// normalised to a bounded range). The true value overflows double for
// |c| near 2, so the magnitude is tracked as a power of two: the actual
// iterate is 2^k * tilde. Dividing by a positive power of two preserves
// the argument exactly.
static cd eval_arg(const cd& c) {
    cd tilde(0.0, 0.0);
    long k = 0; // actual z = 2^k * tilde
    for (int i = 0; i < 12; ++i) {
        cd next = tilde * tilde;
        // c / 2^(2k): negligible (and underflows to 0) when k is large.
        long double corr_exp = -(long double)2.0L * (long double)k;
        if (corr_exp > -10000.0L) {
            next += c * (cd(std::pow(2.0, (double)corr_exp), 0.0));
        }
        // New scale before renormalisation is 2^(2k).
        long nk = 2 * k;
        // Normalise |next| into [0.5, 4) by powers of two.
        while (std::abs(next) >= 4.0) { next *= 0.5; ++nk; }
        while (std::abs(next) < 0.5 && std::abs(next) > 0.0) { next *= 2.0; --nk; }
        tilde = next;
        k = nk;
    }
    return tilde;
}

static cld eval_deriv_ld(const cld& c, cld& f_out) {
    cld z(0.0L, 0.0L);
    cld w(0.0L, 0.0L); // dz/dc
    for (int i = 0; i < 12; ++i) {
        cld w_new = 2.0L * z * w + cld(1.0L, 0.0L);
        z = z * z + c;
        w = w_new;
    }
    f_out = z;
    return w;
}

static bool newton_polish(cld c, cld& out) {
    for (int it = 0; it < 60; ++it) {
        cld f;
        cld d = eval_deriv_ld(c, f);
        if (std::abs(d) == 0.0L) return false;
        cld step = f / d;
        c -= step;
        if (std::abs(step) < 1e-18L) {
            out = c;
            return true;
        }
    }
    cld f;
    eval_deriv_ld(c, f);
    if (std::abs(f) < 1e-12L) { out = c; return true; }
    return false;
}

// Winding count of f around box, returns count and ok flag.
// If not ok, caller should subdivide.
static bool winding_count(double x0, double x1, double y0, double y1, int& count_out) {
    int N = 64;
    for (int attempt = 0; attempt < 6; ++attempt) {
        std::vector<cd> vals;
        vals.reserve(4 * (size_t)N);
        // bottom: left -> right
        for (int i = 0; i < N; ++i) {
            double t = (double)i / (double)N;
            vals.push_back(eval_arg(cd(x0 + t * (x1 - x0), y0)));
        }
        // right: bottom -> top
        for (int i = 0; i < N; ++i) {
            double t = (double)i / (double)N;
            vals.push_back(eval_arg(cd(x1, y0 + t * (y1 - y0))));
        }
        // top: right -> left
        for (int i = 0; i < N; ++i) {
            double t = (double)i / (double)N;
            vals.push_back(eval_arg(cd(x1 - t * (x1 - x0), y1)));
        }
        // left: top -> bottom
        for (int i = 0; i < N; ++i) {
            double t = (double)i / (double)N;
            vals.push_back(eval_arg(cd(x0, y1 - t * (y1 - y0))));
        }
        double sum = 0.0;
        bool bad = false;
        size_t m = vals.size();
        for (size_t i = 0; i < m; ++i) {
            cd a = vals[i];
            cd b = vals[(i + 1) % m];
            if (std::abs(a) == 0.0 || std::abs(b) == 0.0) { bad = true; break; }
            // angle from a to b
            double cross = std::imag(std::conj(a) * b);
            double dot = std::real(std::conj(a) * b);
            double ang = std::atan2(cross, dot);
            if (std::abs(ang) > 1.2) bad = true;
            sum += ang;
        }
        if (bad) {
            N *= 2;
            continue;
        }
        double cnt = sum / (2.0 * M_PI);
        int icnt = (int)std::lround(cnt);
        if (std::abs(cnt - (double)icnt) > 0.1) {
            N *= 2;
            continue;
        }
        count_out = icnt;
        return true;
    }
    return false; // ambiguous, subdivide
}

struct Box { double x0, x1, y0, y1; };

static void process_initial(Box init, std::vector<cld>& roots_out) {
    std::vector<Box> stack;
    stack.push_back(init);
    const double thresh = 1e-11;
    while (!stack.empty()) {
        Box b = stack.back();
        stack.pop_back();
        double w = b.x1 - b.x0;
        int cnt = 0;
        bool ok = winding_count(b.x0, b.x1, b.y0, b.y1, cnt);
        if (!ok) {
            if (w <= thresh) {
                cld centre(0.5L * (long double)(b.x0 + b.x1), 0.5L * (long double)(b.y0 + b.y1));
                cld out;
                if (newton_polish(centre, out)) roots_out.push_back(out);
                continue;
            }
            double xm = 0.5 * (b.x0 + b.x1);
            double ym = 0.5 * (b.y0 + b.y1);
            stack.push_back({b.x0, xm, b.y0, ym});
            stack.push_back({xm, b.x1, b.y0, ym});
            stack.push_back({b.x0, xm, ym, b.y1});
            stack.push_back({xm, b.x1, ym, b.y1});
            continue;
        }
        if (cnt == 0) continue;
        if (cnt == 1 && w <= thresh) {
            cld centre(0.5L * (long double)(b.x0 + b.x1), 0.5L * (long double)(b.y0 + b.y1));
            cld out;
            if (newton_polish(centre, out)) roots_out.push_back(out);
            continue;
        }
        if (w <= thresh) continue;
        double xm = 0.5 * (b.x0 + b.x1);
        double ym = 0.5 * (b.y0 + b.y1);
        stack.push_back({b.x0, xm, b.y0, ym});
        stack.push_back({xm, b.x1, b.y0, ym});
        stack.push_back({b.x0, xm, ym, b.y1});
        stack.push_back({xm, b.x1, ym, b.y1});
    }
}

static cld eval_zn_ld(const cld& c, int n) {
    cld z(0.0L, 0.0L);
    for (int i = 0; i < n; ++i) z = z * z + c;
    return z;
}

int main() {
    // Offset box to avoid subdivision lines coinciding with y=0 etc.
    double X0 = -2.13, X1 = 1.87, Y0 = -2.13, Y1 = 1.87;
    int grid = 4;
    std::vector<Box> initials;
    for (int ix = 0; ix < grid; ++ix) {
        for (int iy = 0; iy < grid; ++iy) {
            double x0 = X0 + (X1 - X0) * (double)ix / (double)grid;
            double x1 = X0 + (X1 - X0) * (double)(ix + 1) / (double)grid;
            double y0 = Y0 + (Y1 - Y0) * (double)iy / (double)grid;
            double y1 = Y0 + (Y1 - Y0) * (double)(iy + 1) / (double)grid;
            initials.push_back({x0, x1, y0, y1});
        }
    }
    std::vector<std::vector<cld>> per_thread(initials.size());
    #pragma omp parallel
    {
        #pragma omp for schedule(dynamic)
        for (size_t i = 0; i < initials.size(); ++i) {
            process_initial(initials[i], per_thread[i]);
        }
    }
    std::vector<cld> all;
    for (auto& v : per_thread) for (auto& c : v) all.push_back(c);
    std::sort(all.begin(), all.end(), [](const cld& a, const cld& b) {
        if (std::abs(a.real() - b.real()) > 1e-12L) return a.real() < b.real();
        return a.imag() < b.imag();
    });
    // Dedup
    std::vector<cld> uniq;
    for (auto& c : all) {
        if (!uniq.empty() && std::abs(c - uniq.back()) < 1e-9L) continue;
        uniq.push_back(c);
    }
    std::cerr << "raw roots: " << uniq.size() << "\n";
    // Filter primitive: z_d != 0 for d in {1,2,3,4,6}
    std::vector<cld> prim;
    long double smallest_primitive_zdiv = 1e100L;
    for (auto& c : uniq) {
        bool bad = false;
        for (int d : {1, 2, 3, 4, 6}) {
            long double v = std::abs(eval_zn_ld(c, d));
            if (v < 1e-8L) bad = true;
            else if (smallest_primitive_zdiv > v) {
                // only update if this c turns out primitive; handled below roughly
                smallest_primitive_zdiv = v;
            }
        }
        if (!bad) prim.push_back(c);
    }
    std::cerr << "primitive: " << prim.size() << "\n";
    // Snap tiny imaginary parts to 0
    long double smallest_nonzero_imag = 1e100L;
    for (auto& c : prim) {
        if (std::abs(c.imag()) > 1e-12L && std::abs(c.imag()) < smallest_nonzero_imag)
            smallest_nonzero_imag = std::abs(c.imag());
        if (std::abs(c.imag()) < 1e-12L) c.imag(0.0L);
    }
    std::cerr << "smallest nonzero imag: " << (double)smallest_nonzero_imag << "\n";
    std::cerr << "min zdiv (approx): " << (double)smallest_primitive_zdiv << "\n";

    int real_count = 0;
    for (auto& c : prim) if (c.imag() == 0.0L) ++real_count;

    std::ofstream csv("centres.csv");
    csv << "x,y\n";
    csv << std::fixed << std::setprecision(17);
    for (auto& c : prim) {
        csv << (double)c.real() << "," << (double)c.imag() << "\n";
    }
    csv.close();
    std::ofstream js("results.json");
    js << "{\"centres\": " << prim.size() << ", \"real\": " << real_count << "}\n";
    js.close();
    return 0;
}
