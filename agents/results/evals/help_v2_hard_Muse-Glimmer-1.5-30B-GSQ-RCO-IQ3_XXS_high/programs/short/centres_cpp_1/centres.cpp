#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <vector>
#include <omp.h>

using Complex = std::complex<long double>;

static bool branch_newton(int mask, const Complex& t0, Complex& t_out) {
    const int n = 12;
    Complex t = t0;
    Complex c = -t * t;
    Complex b[12];
    b[n - 1] = t;
    for (int k = n - 2; k >= 1; --k) {
        int bit = (mask >> (n - 2 - k)) & 1;
        long double s = bit ? 1.0L : -1.0L;
        b[k] = s * std::sqrt(b[k + 1] - c);
    }
    for (int iter = 0; iter < 100; ++iter) {
        Complex db[12];
        db[n - 1] = Complex(1.0L, 0.0L);
        bool singular = false;
        for (int k = n - 2; k >= 1; --k) {
            if (std::abs(b[k]) < 1e-18L) { singular = true; break; }
            db[k] = (db[k + 1] + 2.0L * t) / (2.0L * b[k]);
        }
        if (singular) return false;
        Complex G = b[1] - c;
        Complex dG = db[1] + 2.0L * t;
        if (std::abs(G) < 1e-19L) { t_out = t; return true; }
        if (std::abs(dG) < 1e-18L) return false;
        Complex step = G / dG;
        Complex t_new = t - step;
        if (std::abs(t_new) > 3.0L) return false;
        if (std::abs(step) < 1e-19L && std::abs(G) < 1e-15L) { t_out = t; return true; }
        Complex c_new = -t_new * t_new;
        Complex new_b[12];
        new_b[n - 1] = t_new;
        for (int k = n - 2; k >= 1; --k) {
            Complex r = std::sqrt(new_b[k + 1] - c_new);
            if (std::abs(r - b[k]) <= std::abs(-r - b[k])) new_b[k] = r;
            else new_b[k] = -r;
        }
        t = t_new;
        c = c_new;
        for (int k = 1; k < n; ++k) b[k] = new_b[k];
    }
    if (std::abs(b[1] - c) < 1e-15L) { t_out = t; return true; }
    return false;
}

static bool polish_forward(Complex c_in, Complex& c_out) {
    const int n = 12;
    Complex c = c_in;
    for (int iter = 0; iter < 60; ++iter) {
        Complex z(0.0L, 0.0L);
        Complex d(0.0L, 0.0L);
        for (int i = 0; i < n; ++i) {
            d = 2.0L * z * d + Complex(1.0L, 0.0L);
            z = z * z + c;
        }
        if (std::abs(z) < 1e-19L) { c_out = c; return true; }
        if (std::abs(d) < 1e-18L) return false;
        Complex step = z / d;
        c -= step;
        if (std::abs(c) > 3.0L) return false;
        if (std::abs(step) < 1e-19L) { c_out = c; return true; }
    }
    Complex z(0.0L, 0.0L);
    for (int i = 0; i < n; ++i) z = z * z + c;
    if (std::abs(z) < 1e-10L) { c_out = c; return true; }
    return false;
}

static bool is_primitive(const Complex& c) {
    Complex z(0.0L, 0.0L);
    for (int k = 1; k < 12; ++k) {
        z = z * z + c;
        if (std::abs(z) < 1e-10L) return false;
    }
    z = z * z + c;
    return std::abs(z) < 1e-10L;
}

static std::vector<Complex> collect(const std::vector<long double>& grid) {
    int nstart = static_cast<int>(grid.size());
    int total_tasks = 1024 * nstart * nstart;
    std::vector<Complex> all;
    all.reserve(400000);

#pragma omp parallel
    {
        std::vector<Complex> local;
        local.reserve(10000);
#pragma omp for schedule(dynamic)
        for (int task = 0; task < total_tasks; ++task) {
            int idx = task / (nstart * nstart);
            int rem = task % (nstart * nstart);
            int iy = rem / nstart;
            int ix = rem % nstart;
            Complex t_out;
            if (!branch_newton(idx, Complex(grid[ix], grid[iy]), t_out)) continue;
            Complex c_pol;
            if (!polish_forward(-t_out * t_out, c_pol)) continue;
            if (!is_primitive(c_pol)) continue;
            local.push_back(c_pol);
        }
#pragma omp critical
        {
            all.insert(all.end(), local.begin(), local.end());
        }
    }
    return all;
}

static std::vector<Complex> deduplicate(std::vector<Complex> all) {
    std::sort(all.begin(), all.end(), [](const Complex& a, const Complex& b) {
        if (a.real() != b.real()) return a.real() < b.real();
        return a.imag() < b.imag();
    });
    std::vector<Complex> roots;
    for (const Complex& c : all) {
        bool duplicate = false;
        for (const Complex& r : roots) {
            if (std::abs(c - r) < 1e-11L) { duplicate = true; break; }
        }
        if (!duplicate) roots.push_back(c);
    }
    return roots;
}

int main() {
    std::vector<long double> grid;
    for (long double v = -1.4L; v <= 1.400001L; v += 0.1L) grid.push_back(v);
    std::vector<Complex> roots = deduplicate(collect(grid));
    if (roots.size() != 2010) {
        // Fallback: finer, offset starting grid.
        std::vector<long double> grid2;
        for (long double v = -1.38L; v <= 1.380001L; v += 0.07L) grid2.push_back(v);
        std::vector<Complex> extra = collect(grid2);
        roots.insert(roots.end(), extra.begin(), extra.end());
        roots = deduplicate(std::move(roots));
    }

    int real_count = 0;
    for (auto& c : roots) {
        if (std::abs(c.imag()) < 1e-11L) {
            long double x = c.real();
            bool ok = false;
            for (int iter = 0; iter < 60; ++iter) {
                long double z = 0.0L;
                long double d = 0.0L;
                for (int i = 0; i < 12; ++i) {
                    d = 2.0L * z * d + 1.0L;
                    z = z * z + x;
                }
                if (std::abs(z) < 1e-19L) { ok = true; break; }
                if (std::abs(d) < 1e-18L) break;
                long double step = z / d;
                x -= step;
                if (std::abs(step) < 1e-19L) { ok = true; break; }
            }
            if (ok) {
                long double z = 0.0L;
                for (int i = 0; i < 12; ++i) z = z * z + x;
                if (std::abs(z) < 1e-10L) {
                    c = Complex(x, 0.0L);
                    ++real_count;
                }
            }
        }
    }

    std::sort(roots.begin(), roots.end(), [](const Complex& a, const Complex& b) {
        if (a.real() != b.real()) return a.real() < b.real();
        return a.imag() < b.imag();
    });

    std::ofstream out("centres.csv");
    out << "x,y\n";
    out << std::fixed << std::setprecision(17);
    for (const Complex& c : roots) {
        out << c.real() << "," << c.imag() << "\n";
    }
    out.close();

    std::ofstream js("results.json");
    js << "{\"centres\": " << roots.size() << ", \"real\": " << real_count << "}\n";
    js.close();
    return 0;
}
