#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <vector>
#include <omp.h>

using ComplexLD = std::complex<long double>;

struct Scaled {
    double re = 0.0;
    double im = 0.0;
    int e = 0;
    bool zero = true;
};

Scaled make_scaled(double re, double im, int e) {
    if (re == 0.0 && im == 0.0) {
        Scaled s;
        s.zero = true;
        return s;
    }
    double m = std::max(std::fabs(re), std::fabs(im));
    int k = 0;
    std::frexp(m, &k); // m = frac * 2^k, frac in [0.5,1)
    double scale = std::ldexp(1.0, 1 - k);
    Scaled s;
    s.re = re * scale;
    s.im = im * scale;
    s.e = e + k - 1;
    s.zero = false;
    return s;
}

Scaled from_double(std::complex<double> z) {
    return make_scaled(z.real(), z.imag(), 0);
}

Scaled add_scaled(const Scaled& x, const Scaled& y, int sign) {
    if (x.zero) {
        if (y.zero) return Scaled{};
        if (sign > 0) return y;
        Scaled r = y;
        r.re = -r.re;
        r.im = -r.im;
        return r;
    }
    if (y.zero) return x;
    if (x.e > y.e) {
        if (x.e - y.e > 60) return x;
        double dy = std::ldexp(1.0, y.e - x.e);
        return make_scaled(x.re + sign * y.re * dy, x.im + sign * y.im * dy, x.e);
    }
    if (y.e - x.e > 60) {
        if (sign > 0) return y;
        Scaled r = y;
        r.re = -r.re;
        r.im = -r.im;
        return r;
    }
    double dx = std::ldexp(1.0, x.e - y.e);
    return make_scaled(x.re * dx + sign * y.re, x.im * dx + sign * y.im, y.e);
}

Scaled mul_scaled(const Scaled& x, const Scaled& y) {
    if (x.zero || y.zero) return Scaled{};
    return make_scaled(x.re * y.re - x.im * y.im, x.re * y.im + x.im * y.re, x.e + y.e);
}

Scaled F_scaled(std::complex<double> t) {
    Scaled t2 = from_double(t * t);
    Scaled u = make_scaled(-t2.re, -t2.im, t2.e);
    for (int i = 0; i < 10; ++i) {
        u = add_scaled(mul_scaled(u, u), t2, -1);
    }
    return add_scaled(u, from_double(t), -1);
}

void angle_log(const Scaled& s, double& ang, double& lg) {
    ang = std::atan2(s.im, s.re);
    lg = static_cast<double>(s.e) + std::log2(std::hypot(s.re, s.im));
}

struct ZeroBoundary {};

void rec_segment(std::complex<double> p, std::complex<double> q, const Scaled& fp, int depth, double& total) {
    Scaled fq = F_scaled(q);
    if (fq.zero || fp.zero) throw ZeroBoundary{};
    double a0 = 0.0, l0 = 0.0, a1 = 0.0, l1 = 0.0;
    angle_log(fp, a0, l0);
    angle_log(fq, a1, l1);
    double d = a1 - a0;
    while (d > M_PI) d -= 2.0 * M_PI;
    while (d <= -M_PI) d += 2.0 * M_PI;
    bool accept = false;
    if (depth < 45 && std::fabs(l1 - l0) <= 0.07) {
        double r = std::exp(l0 - l1); // |fp|/|fq|
        double rel = 0.0;
        if (r >= 1.0) {
            rel = std::sqrt(r * r + 1.0 - 2.0 * r * std::cos(d));
        } else {
            rel = std::sqrt(1.0 + 1.0 / (r * r) - 2.0 * std::cos(d) / r);
        }
        if (rel < 0.07) accept = true;
    }
    if (accept || depth >= 30) {
        total += d;
        return;
    }
    std::complex<double> m = (p + q) * 0.5;
    Scaled fm = F_scaled(m);
    if (fm.zero) throw ZeroBoundary{};
    rec_segment(p, m, fp, depth + 1, total);
    rec_segment(m, q, fm, depth + 1, total);
}

bool winding_count(double x0, double x1, double y0, double y1, int& cnt) {
    std::complex<double> corners[4] = {
        {x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}
    };
    double total = 0.0;
    try {
        for (int i = 0; i < 4; ++i) {
            std::complex<double> p = corners[i];
            std::complex<double> q = corners[(i + 1) % 4];
            Scaled fp = F_scaled(p);
            if (fp.zero) throw ZeroBoundary{};
            rec_segment(p, q, fp, 0, total);
        }
    } catch (ZeroBoundary&) {
        return false;
    }
    cnt = static_cast<int>(std::lround(total / (2.0 * M_PI)));
    return true;
}

ComplexLD F_ld(ComplexLD t) {
    ComplexLD u = -t * t;
    for (int i = 0; i < 10; ++i) u = u * u - t * t;
    return u - t;
}

ComplexLD Fp_ld(ComplexLD t) {
    ComplexLD u = -t * t;
    ComplexLD du = -2.0L * t;
    for (int i = 0; i < 10; ++i) {
        du = 2.0L * u * du - 2.0L * t;
        u = u * u - t * t;
    }
    return du - 1.0L;
}

bool newton(ComplexLD t, ComplexLD& out) {
    for (int iter = 0; iter < 60; ++iter) {
        ComplexLD f = F_ld(t);
        if (std::abs(f) < 1e-18L) {
            out = t;
            return true;
        }
        ComplexLD d = Fp_ld(t);
        if (d == ComplexLD(0.0L, 0.0L)) return false;
        ComplexLD step = f / d;
        // damped Newton: halve step until residual decreases
        long double lam = 1.0L;
        ComplexLD nt = t - step;
        for (int halv = 0; halv < 40; ++halv) {
            if (std::abs(F_ld(nt)) < std::abs(f)) break;
            lam *= 0.5L;
            nt = t - lam * step;
        }
        t = nt;
        if (std::abs(lam * step) < 1e-17L) {
            out = t;
            return true;
        }
    }
    out = t;
    return std::abs(F_ld(t)) < 1e-12L;
}

struct Box {
    double x0, x1, y0, y1;
};

void process_box(const Box& box, int depth, std::vector<ComplexLD>& local) {
    int cnt = 0;
    bool ok = winding_count(box.x0, box.x1, box.y0, box.y1, cnt);

    if (!ok) {
        if (box.x1 - box.x0 < 1e-9) {
            ComplexLD r;
            if (newton(ComplexLD((box.x0 + box.x1) * 0.5, (box.y0 + box.y1) * 0.5), r)) {
                local.push_back(r);
            }
            return;
        }
        Box sub[4] = {
            {(box.x0 + box.x1) * 0.5, box.x1, box.y0, (box.y0 + box.y1) * 0.5},
            {box.x0, (box.x0 + box.x1) * 0.5, box.y0, (box.y0 + box.y1) * 0.5},
            {(box.x0 + box.x1) * 0.5, box.x1, (box.y0 + box.y1) * 0.5, box.y1},
            {box.x0, (box.x0 + box.x1) * 0.5, (box.y0 + box.y1) * 0.5, box.y1}
        };
        // Fix ordering: sub[0] should be NE? Actually first entry above is wrong x-range.
        // Rebuild explicitly to avoid confusion.
        double xm = (box.x0 + box.x1) * 0.5;
        double ym = (box.y0 + box.y1) * 0.5;
        sub[0] = Box{box.x0, xm, box.y0, ym};
        sub[1] = Box{xm, box.x1, box.y0, ym};
        sub[2] = Box{box.x0, xm, ym, box.y1};
        sub[3] = Box{xm, box.x1, ym, box.y1};
        for (const auto& s : sub) process_box(s, depth + 1, local);
        return;
    }
    if (cnt == 0) return;
    if (cnt == 1 && box.x1 - box.x0 > 1e-4) {
        double xm = (box.x0 + box.x1) * 0.5;
        double ym = (box.y0 + box.y1) * 0.5;
        Box sub[4] = {
            Box{box.x0, xm, box.y0, ym}, Box{xm, box.x1, box.y0, ym},
            Box{box.x0, xm, ym, box.y1}, Box{xm, box.x1, ym, box.y1}
        };
        for (const auto& s : sub) process_box(s, depth + 1, local);
        return;
    }
    if (cnt == 1) {
        ComplexLD r;
        bool oknew = newton(ComplexLD((box.x0 + box.x1) * 0.5, (box.y0 + box.y1) * 0.5), r);
        if (oknew &&
            r.real() >= box.x0 - 1e-12L && r.real() <= box.x1 + 1e-12L &&
            r.imag() >= box.y0 - 1e-12L && r.imag() <= box.y1 + 1e-12L) {
            local.push_back(r);
            return;
        }
        if (box.x1 - box.x0 < 1e-8) return;
        double xm = (box.x0 + box.x1) * 0.5;
        double ym = (box.y0 + box.y1) * 0.5;
        Box sub[4] = {
            Box{box.x0, xm, box.y0, ym}, Box{xm, box.x1, box.y0, ym},
            Box{box.x0, xm, ym, box.y1}, Box{xm, box.x1, ym, box.y1}
        };
        for (const auto& s : sub) process_box(s, depth + 1, local);
        return;
    }
    if (depth > 30) return;
    double xm = (box.x0 + box.x1) * 0.5;
    double ym = (box.y0 + box.y1) * 0.5;
    Box sub[4] = {
        Box{box.x0, xm, box.y0, ym}, Box{xm, box.x1, box.y0, ym},
        Box{box.x0, xm, ym, box.y1}, Box{xm, box.x1, ym, box.y1}
    };
    for (const auto& s : sub) process_box(s, depth + 1, local);
}

long double F_real(long double t) {
    long double u = -t * t;
    for (int i = 0; i < 10; ++i) u = u * u - t * t;
    return u - t;
}

int main() {
    double X0 = -1.47, X1 = 1.44, Y0 = -1.47, Y1 = 1.44;
    std::vector<ComplexLD> all_roots;
    std::mutex mutex;
    std::vector<Box> initial;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            double x0 = X0 + (X1 - X0) * i / 4.0;
            double x1 = X0 + (X1 - X0) * (i + 1) / 4.0;
            double y0 = Y0 + (Y1 - Y0) * j / 4.0;
            double y1 = Y0 + (Y1 - Y0) * (j + 1) / 4.0;
            initial.push_back(Box{x0, x1, y0, y1});
        }
    }
    #pragma omp parallel for schedule(dynamic)
    for (std::size_t idx = 0; idx < initial.size(); ++idx) {
        std::vector<ComplexLD> local;
        process_box(initial[idx], 0, local);
        std::lock_guard<std::mutex> lock(mutex);
        all_roots.insert(all_roots.end(), local.begin(), local.end());
    }
    std::sort(all_roots.begin(), all_roots.end(), [](const ComplexLD& a, const ComplexLD& b) {
        if (std::fabs(a.real() - b.real()) > 1e-12L) return a.real() < b.real();
        return a.imag() < b.imag();
    });
    std::vector<ComplexLD> uniq;
    for (const auto& r : all_roots) {
        if (!uniq.empty() && std::abs(r - uniq.back()) < 1e-9L) continue;
        uniq.push_back(r);
    }
    std::vector<ComplexLD> centres;
    for (const auto& t : uniq) {
        ComplexLD c = -t * t;
        ComplexLD z(0.0L, 0.0L);
        bool early = false;
        for (int k = 1; k <= 11; ++k) {
            z = z * z + c;
            if (std::abs(z) < 1e-12L) { early = true; break; }
        }
        if (!early) centres.push_back(c);
    }
    // Supplement with a dense scan of the real line (catches clustered real roots).
    {
        const long double step = 5e-7L;
        long double x = -1.47L;
        long double prev = F_real(x);
        while (x < 1.44L) {
            long double xn = x + step;
            long double fn = F_real(xn);
            if (prev * fn < 0.0L) {
                long double a = x, b = xn;
                for (int it = 0; it < 120; ++it) {
                    long double m = (a + b) * 0.5L;
                    if (F_real(a) * F_real(m) <= 0.0L) b = m; else a = m;
                }
                ComplexLD c = ComplexLD(-(a + b) * (a + b) * 0.25L, 0.0L);
                ComplexLD z(0.0L, 0.0L);
                bool early = false;
                for (int k = 1; k <= 11; ++k) {
                    z = z * z + c;
                    if (std::abs(z) < 1e-12L) { early = true; break; }
                }
                if (!early) {
                    bool dup = false;
                    for (const auto& e : centres) if (std::abs(e - c) < 1e-9L) dup = true;
                    if (!dup) centres.push_back(c);
                }
            }
            x = xn;
            prev = fn;
        }
    }
    // Snap real axis values.
    long long real_count = 0;
    for (auto& c : centres) {
        if (std::fabs(c.imag()) < 1e-10L) {
            c.imag(0.0L);
            ++real_count;
        }
    }
    std::sort(centres.begin(), centres.end(), [](const ComplexLD& a, const ComplexLD& b) {
        if (std::fabs(a.real() - b.real()) > 1e-12L) return a.real() < b.real();
        return a.imag() < b.imag();
    });
    std::ofstream csv("centres.csv");
    csv << "x,y\n";
    csv << std::fixed << std::setprecision(17);
    for (const auto& c : centres) {
        csv << static_cast<double>(c.real()) << ',' << static_cast<double>(c.imag()) << '\n';
    }
    csv.close();
    std::ofstream js("results.json");
    js << "{\"centres\": " << centres.size() << ", \"real\": " << real_count << "}\n";
    js.close();
    return 0;
}
