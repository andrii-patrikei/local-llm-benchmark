#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

struct SComplex {
    double re = 0.0;
    double im = 0.0;
    int e = 0;  // value = (re + i*im) * 2^e, magnitude in [1,2) if nonzero
};

SComplex normalizeRaw(double re, double im) {
    if (re == 0.0 && im == 0.0) {
        return SComplex{0.0, 0.0, 0};
    }
    double mag = std::hypot(re, im);
    int expv = 0;
    std::frexp(mag, &expv);
    int k = expv - 1;
    return SComplex{std::ldexp(re, -k), std::ldexp(im, -k), k};
}

SComplex addScaled(const SComplex& a, const SComplex& b) {
    if (a.re == 0.0 && a.im == 0.0) return b;
    if (b.re == 0.0 && b.im == 0.0) return a;
    int bigE = (a.e > b.e) ? a.e : b.e;
    double re = std::ldexp(a.re, a.e - bigE) + std::ldexp(b.re, b.e - bigE);
    double im = std::ldexp(a.im, a.e - bigE) + std::ldexp(b.im, b.e - bigE);
    SComplex r = normalizeRaw(re, im);
    r.e += bigE;
    return r;
}

bool ratioPdOrdinary(const std::complex<double>& c, std::complex<double>& out) {
    std::complex<double> z(0.0, 0.0);
    std::complex<double> dz(0.0, 0.0);
    for (int i = 0; i < 12; ++i) {
        dz = 2.0 * z * dz + std::complex<double>(1.0, 0.0);
        z = z * z + c;
        if (!std::isfinite(z.real()) || !std::isfinite(z.imag()) ||
            !std::isfinite(dz.real()) || !std::isfinite(dz.imag())) {
            return false;
        }
    }
    if (z == std::complex<double>(0.0, 0.0)) return false;
    out = dz / z;
    return true;
}

bool ratioPdScaled(const std::complex<double>& c, std::complex<double>& out) {
    SComplex z{0.0, 0.0, 0};
    SComplex dz{0.0, 0.0, 0};
    for (int i = 0; i < 12; ++i) {
        SComplex prod{0.0, 0.0, 0};
        if (!((z.re == 0.0 && z.im == 0.0) || (dz.re == 0.0 && dz.im == 0.0))) {
            double re = 2.0 * (z.re * dz.re - z.im * dz.im);
            double im = 2.0 * (z.re * dz.im + z.im * dz.re);
            SComplex p = normalizeRaw(re, im);
            p.e += z.e + dz.e;
            prod = p;
        }
        SComplex dzNew = addScaled(prod, SComplex{1.0, 0.0, 0});
        double reSq = z.re * z.re - z.im * z.im;
        double imSq = 2.0 * z.re * z.im;
        SComplex sq = normalizeRaw(reSq, imSq);
        sq.e += 2 * z.e;
        SComplex zNew = addScaled(sq, SComplex{c.real(), c.imag(), 0});
        z = zNew;
        dz = dzNew;
    }
    if (z.re == 0.0 && z.im == 0.0) return false;
    double denom = z.re * z.re + z.im * z.im;
    double re = (dz.re * z.re + dz.im * z.im) / denom;
    double im = (dz.im * z.re - dz.re * z.im) / denom;
    int dexp = dz.e - z.e;
    out = std::complex<double>(std::ldexp(re, dexp), std::ldexp(im, dexp));
    return true;
}

bool ratioPd(const std::complex<double>& c, std::complex<double>& out) {
    if (ratioPdOrdinary(c, out)) return true;
    return ratioPdScaled(c, out);
}

bool integrandValue(double t, const std::complex<double>& a, const std::complex<double>& b,
                    std::complex<double>& out) {
    std::complex<double> c = a + t * (b - a);
    std::complex<double> ratio;
    if (!ratioPd(c, ratio)) return false;
    out = ratio * (b - a);
    return true;
}

std::complex<double> simpsonValue(const std::complex<double>& f0, const std::complex<double>& fm,
                                  const std::complex<double>& f1, double h) {
    return (h / 6.0) * (f0 + 4.0 * fm + f1);
}

bool adaptiveRec(const std::complex<double>& a, const std::complex<double>& b, double lo, double hi,
                 const std::complex<double>& flo, const std::complex<double>& fmid,
                 const std::complex<double>& fhi, double eps, int depth, std::complex<double>& out) {
    double mid = (lo + hi) / 2.0;
    double q1 = (lo + mid) / 2.0;
    double q2 = (mid + hi) / 2.0;
    std::complex<double> fq1;
    std::complex<double> fq2;
    if (!integrandValue(q1, a, b, fq1)) return false;
    if (!integrandValue(q2, a, b, fq2)) return false;
    std::complex<double> left = simpsonValue(flo, fq1, fmid, mid - lo);
    std::complex<double> right = simpsonValue(fmid, fq2, fhi, hi - mid);
    std::complex<double> whole = simpsonValue(flo, fmid, fhi, hi - lo);
    std::complex<double> diff = left + right - whole;
    if (depth > 30) {
        out = left + right + diff / 15.0;
        return true;
    }
    if (std::abs(diff) <= 15.0 * eps) {
        out = left + right + diff / 15.0;
        return true;
    }
    std::complex<double> leftOut;
    if (!adaptiveRec(a, b, lo, mid, flo, fq1, fmid, eps / 2.0, depth + 1, leftOut)) return false;
    std::complex<double> rightOut;
    if (!adaptiveRec(a, b, mid, hi, fmid, fq2, fhi, eps / 2.0, depth + 1, rightOut)) return false;
    out = leftOut + rightOut;
    return true;
}

bool adaptiveEdge(const std::complex<double>& a, const std::complex<double>& b, double eps,
                  std::complex<double>& out) {
    std::complex<double> f0;
    std::complex<double> fm;
    std::complex<double> f1;
    if (!integrandValue(0.0, a, b, f0)) return false;
    if (!integrandValue(0.5, a, b, fm)) return false;
    if (!integrandValue(1.0, a, b, f1)) return false;
    return adaptiveRec(a, b, 0.0, 1.0, f0, fm, f1, eps, 0, out);
}

// Winding number of P12 around box (counterclockwise). -1 on failure.
int windingNumber(double x0, double x1, double y0, double y1) {
    std::complex<double> corners[4] = {
        std::complex<double>(x0, y0), std::complex<double>(x1, y0),
        std::complex<double>(x1, y1), std::complex<double>(x0, y1)};
    std::complex<double> total(0.0, 0.0);
    for (int i = 0; i < 4; ++i) {
        std::complex<double> val;
        if (!adaptiveEdge(corners[i], corners[(i + 1) % 4], 1e-7, val)) return -1;
        total += val;
    }
    double twoPi = 2.0 * std::acos(-1.0);
    double wReal = total.imag() / twoPi;
    double wImag = -total.real() / twoPi;
    double nearest = std::round(wReal);
    if (std::abs(wImag) > 0.01 || std::abs(wReal - nearest) > 0.01) return -1;
    return static_cast<int>(nearest);
}

bool evalPdLd(const std::complex<long double>& c, std::complex<long double>& zOut,
              std::complex<long double>& dzOut) {
    std::complex<long double> z(0.0L, 0.0L);
    std::complex<long double> dz(0.0L, 0.0L);
    for (int i = 0; i < 12; ++i) {
        dz = 2.0L * z * dz + std::complex<long double>(1.0L, 0.0L);
        z = z * z + c;
    }
    zOut = z;
    dzOut = dz;
    return std::isfinite(z.real()) && std::isfinite(z.imag()) &&
           std::isfinite(dz.real()) && std::isfinite(dz.imag());
}

bool newtonComplex(const std::complex<long double>& start, std::complex<long double>& out) {
    std::complex<long double> c = start;
    for (int iter = 0; iter < 100; ++iter) {
        std::complex<long double> z;
        std::complex<long double> dz;
        if (!evalPdLd(c, z, dz)) return false;
        if (std::abs(z) < 1e-18L) {
            out = c;
            return true;
        }
        if (std::abs(dz) == 0.0L) return false;
        std::complex<long double> step = z / dz;
        c -= step;
        if (std::abs(step) < 1e-18L) {
            std::complex<long double> z2;
            std::complex<long double> dz2;
            if (!evalPdLd(c, z2, dz2)) return false;
            if (std::abs(z2) < 1e-12L) {
                out = c;
                return true;
            }
        }
    }
    std::complex<long double> z;
    std::complex<long double> dz;
    if (!evalPdLd(c, z, dz)) return false;
    if (std::abs(z) < 1e-12L) {
        out = c;
        return true;
    }
    return false;
}

bool newtonReal(long double start, long double& out) {
    long double x = start;
    for (int iter = 0; iter < 100; ++iter) {
        long double z = 0.0L;
        long double dz = 0.0L;
        for (int i = 0; i < 12; ++i) {
            dz = 2.0L * z * dz + 1.0L;
            z = z * z + x;
        }
        if (!std::isfinite(z) || !std::isfinite(dz)) return false;
        if (std::fabsl(z) < 1e-18L) {
            out = x;
            return true;
        }
        if (dz == 0.0L) return false;
        long double step = z / dz;
        x -= step;
        if (std::fabsl(step) < 1e-18L) {
            long double z2 = 0.0L;
            long double dz2 = 0.0L;
            for (int i = 0; i < 12; ++i) {
                dz2 = 2.0L * z2 * dz2 + 1.0L;
                z2 = z2 * z2 + x;
            }
            if (std::fabsl(z2) < 1e-12L) {
                out = x;
                return true;
            }
        }
    }
    long double z = 0.0L;
    long double dz = 0.0L;
    for (int i = 0; i < 12; ++i) {
        dz = 2.0L * z * dz + 1.0L;
        z = z * z + x;
    }
    if (std::fabsl(z) < 1e-12L) {
        out = x;
        return true;
    }
    return false;
}

bool isPrimitive(const std::complex<long double>& c) {
    std::complex<long double> z(0.0L, 0.0L);
    for (int k = 1; k <= 11; ++k) {
        z = z * z + c;
        if (std::abs(z) < 1e-8L) return false;
    }
    return true;
}

struct Box {
    double x0, x1, y0, y1;
};

void subdivide(const Box& b, std::vector<Box>& out) {
    double mx = b.x0 + (b.x1 - b.x0) / 3.0;
    double my = b.y0 + (b.y1 - b.y0) / 3.0;
    out.push_back(Box{b.x0, mx, b.y0, my});
    out.push_back(Box{mx, b.x1, b.y0, my});
    out.push_back(Box{b.x0, mx, my, b.y1});
    out.push_back(Box{mx, b.x1, my, b.y1});
}

}  // namespace

int main() {
    std::vector<Box> current;
    current.push_back(Box{-2.0, 2.0, -2.0, 2.0});
    std::vector<std::complex<long double>> allRoots;
    long long visited = 0;
    const double thresh = 2e-4;
    while (!current.empty()) {
        std::vector<int> ws(current.size(), -1);
        for (std::size_t i = 0; i < current.size(); ++i) {
            ws[i] = windingNumber(current[i].x0, current[i].x1, current[i].y0, current[i].y1);
        }
        visited += static_cast<long long>(current.size());
        std::vector<Box> next;
        std::vector<Box> ready;
        for (std::size_t i = 0; i < current.size(); ++i) {
            const Box& b = current[i];
            if (ws[i] == 0) continue;
            double size = (b.x1 - b.x0 > b.y1 - b.y0) ? (b.x1 - b.x0) : (b.y1 - b.y0);
            if (ws[i] == 1 && size <= thresh) {
                ready.push_back(b);
            } else {
                subdivide(b, next);
            }
        }
        std::vector<std::complex<long double>> found(ready.size());
        std::vector<bool> ok(ready.size(), false);
        for (std::size_t i = 0; i < ready.size(); ++i) {
            const Box& b = ready[i];
            std::complex<long double> start((b.x0 + b.x1) / 2.0, (b.y0 + b.y1) / 2.0);
            std::complex<long double> r;
            if (newtonComplex(start, r)) {
                double margin = 1e-9;
                if (r.real() >= b.x0 - margin && r.real() <= b.x1 + margin &&
                    r.imag() >= b.y0 - margin && r.imag() <= b.y1 + margin) {
                    found[i] = r;
                    ok[i] = true;
                }
            }
        }
        for (std::size_t i = 0; i < ready.size(); ++i) {
            if (ok[i]) {
                allRoots.push_back(found[i]);
            } else {
                subdivide(ready[i], next);
            }
        }
        current.swap(next);
    }
    std::vector<std::complex<long double>> centres;
    for (const auto& r : allRoots) {
        if (isPrimitive(r)) centres.push_back(r);
    }
    std::sort(centres.begin(), centres.end(), [](const std::complex<long double>& a,
                                                  const std::complex<long double>& b) {
        if (a.real() != b.real()) return a.real() < b.real();
        return a.imag() < b.imag();
    });
    std::vector<std::complex<long double>> finalCentres;
    int realCount = 0;
    for (const auto& r : centres) {
        if (std::fabsl(r.imag()) < 1e-11L) {
            long double xr;
            if (newtonReal(r.real(), xr) && std::fabsl(xr - r.real()) < 1e-9L) {
                finalCentres.push_back(std::complex<long double>(xr, 0.0L));
                ++realCount;
                continue;
            }
        }
        finalCentres.push_back(r);
    }
    std::ofstream csv("centres.csv");
    csv << "x,y\n";
    csv << std::fixed << std::setprecision(17);
    for (const auto& r : finalCentres) {
        csv << static_cast<double>(r.real()) << ',' << static_cast<double>(r.imag()) << '\n';
    }
    csv.close();
    std::ofstream json("results.json");
    json << "{\"centres\": " << finalCentres.size() << ", \"real\": " << realCount << "}\n";
    json.close();
    std::cout << "visited boxes: " << visited << '\n';
    std::cout << "all roots: " << allRoots.size() << '\n';
    std::cout << "centres: " << finalCentres.size() << " real: " << realCount << '\n';
    return 0;
}
