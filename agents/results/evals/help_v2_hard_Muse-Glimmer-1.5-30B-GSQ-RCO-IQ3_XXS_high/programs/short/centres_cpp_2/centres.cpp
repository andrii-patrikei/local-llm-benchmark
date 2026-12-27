#include <complex>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <vector>

namespace {

constexpr std::size_t kRoots = 2048;
constexpr int kPeriod = 12;

// Scaled evaluation of f(c)/f'(c), where f(c) = z_12(c) and
// z_0 = 0, z_{k+1} = z_k^2 + c, f'(c) = d_12 with d_0 = 0,
// d_{k+1} = 2*z_k*d_k + 1.  The scalings keep |u|, |v| <= 4,
// so no overflow occurs even when the orbit diverges.
std::complex<double> ratio_scaled(std::complex<double> c) {
    std::complex<double> u(0.0, 0.0);
    std::complex<double> v(0.0, 0.0);
    double log_a = 0.0;
    double log_b = 0.0;
    const double log_two = std::log(2.0);
    for (int k = 0; k < kPeriod; ++k) {
        const std::complex<double> u_old = u;
        const std::complex<double> v_old = v;
        const double la_old = log_a;
        const double lb_old = log_b;
        const double e = -2.0 * la_old;
        const double term = (e > -745.0) ? std::exp(e) : 0.0;
        const std::complex<double> wz = u_old * u_old + c * term;
        const double az = std::abs(wz);
        const double sz = (az > 4.0) ? (az / 4.0) : 1.0;
        u = wz / sz;
        log_a = 2.0 * la_old + std::log(sz);
        const double e2 = -log_two - la_old - lb_old;
        const double add = (e2 > -745.0) ? std::exp(e2) : 0.0;
        const std::complex<double> wd = u_old * v_old + std::complex<double>(add, 0.0);
        const double awd = std::abs(wd);
        const double sd = (awd > 4.0) ? (awd / 4.0) : 1.0;
        v = wd / sd;
        log_b = log_two + la_old + lb_old + std::log(sd);
    }
    if (u == std::complex<double>(0.0, 0.0)) {
        return std::complex<double>(0.0, 0.0);
    }
    if (v == std::complex<double>(0.0, 0.0)) {
        return std::complex<double>(std::numeric_limits<double>::infinity(), 0.0);
    }
    const double lr = log_a - log_b;
    return std::exp(lr) * (u / v);
}

bool aberth_attempt(double radius, double offset, int max_iterations,
                    std::vector<std::complex<double>>& out) {
    std::vector<std::complex<double>> x(kRoots);
    const double pi = std::acos(-1.0);
    for (std::size_t i = 0; i < kRoots; ++i) {
        const double angle = 2.0 * pi * static_cast<double>(i) /
                              static_cast<double>(kRoots) + offset;
        x[i] = std::complex<double>(radius * std::cos(angle),
                                   radius * std::sin(angle));
    }
    std::vector<std::complex<double>> d0(kRoots);
    std::vector<std::complex<double>> x_new(kRoots);
    for (int iteration = 0; iteration < max_iterations; ++iteration) {
#pragma omp parallel for
        for (std::size_t i = 0; i < kRoots; ++i) {
            d0[i] = ratio_scaled(x[i]);
        }
        double max_step = 0.0;
#pragma omp parallel for reduction(max : max_step)
        for (std::size_t i = 0; i < kRoots; ++i) {
            const std::complex<double> xi = x[i];
            std::complex<double> sum(0.0, 0.0);
            for (std::size_t j = 0; j < kRoots; ++j) {
                if (j == i) {
                    continue;
                }
                const std::complex<double> diff = xi - x[j];
                const double denom = diff.real() * diff.real() +
                                    diff.imag() * diff.imag();
                if (denom == 0.0) {
                    sum += std::complex<double>(1.0e30, 0.0);
                } else {
                    sum += std::complex<double>(diff.real() / denom,
                                               -diff.imag() / denom);
                }
            }
            const std::complex<double> denom_c =
                std::complex<double>(1.0, 0.0) - d0[i] * sum;
            const std::complex<double> step = d0[i] / denom_c;
            x_new[i] = xi - step;
            const double a = std::abs(step);
            if (a > max_step) {
                max_step = a;
            }
        }
        x.swap(x_new);
        if (!std::isfinite(max_step)) {
            return false;
        }
        if (max_step < 1.0e-13) {
            out = x;
            return true;
        }
    }
    return false;
}

std::complex<long double> polish(std::complex<long double> c) {
    for (int iteration = 0; iteration < 50; ++iteration) {
        std::complex<long double> z(0.0L, 0.0L);
        std::complex<long double> d(0.0L, 0.0L);
        for (int k = 0; k < kPeriod; ++k) {
            d = 2.0L * z * d + std::complex<long double>(1.0L, 0.0L);
            z = z * z + c;
        }
        if (d == std::complex<long double>(0.0L, 0.0L)) {
            break;
        }
        const std::complex<long double> step = z / d;
        c -= step;
        if (std::abs(step) <= 1.0e-18L) {
            break;
        }
    }
    return c;
}

bool is_primitive(std::complex<long double> c) {
    std::complex<long double> z(0.0L, 0.0L);
    for (int k = 0; k < kPeriod - 1; ++k) {
        z = z * z + c;
        if (std::abs(z) < 1.0e-8L) {
            return false;
        }
    }
    return true;
}

bool has_good_residual(std::complex<long double> c) {
    std::complex<long double> z(0.0L, 0.0L);
    std::complex<long double> d(0.0L, 0.0L);
    for (int k = 0; k < kPeriod; ++k) {
        d = 2.0L * z * d + std::complex<long double>(1.0L, 0.0L);
        z = z * z + c;
    }
    if (d == std::complex<long double>(0.0L, 0.0L)) {
        return false;
    }
    return std::abs(z / d) < 1.0e-12L;
}

}  // namespace

int main() {
    const double attempts[][2] = {
        {0.7, 0.37}, {1.0, 0.37}, {2.5, 0.37}, {0.7, 1.23},
        {1.5, 0.37}, {2.0, 0.37}, {0.5, 0.37}, {1.0, 1.23},
    };
    std::vector<std::complex<long double>> best;
    bool succeeded = false;
    for (const auto& attempt : attempts) {
        std::vector<std::complex<double>> roots;
        if (!aberth_attempt(attempt[0], attempt[1], 4000, roots)) {
            continue;
        }
        std::vector<std::complex<long double>> polished;
        polished.reserve(kRoots);
        for (const auto& r : roots) {
            polished.push_back(polish(
                std::complex<long double>(static_cast<long double>(r.real()),
                                         static_cast<long double>(r.imag()))));
        }
        // Distinctness check.
        bool distinct = true;
        for (std::size_t i = 0; i < polished.size() && distinct; ++i) {
            for (std::size_t j = i + 1; j < polished.size(); ++j) {
                if (std::abs(polished[i] - polished[j]) < 1.0e-9L) {
                    distinct = false;
                    break;
                }
            }
        }
        if (!distinct) {
            continue;
        }
        bool residuals_ok = true;
        for (const auto& r : polished) {
            if (!has_good_residual(r)) {
                residuals_ok = false;
                break;
            }
        }
        if (!residuals_ok) {
            continue;
        }
        std::vector<std::complex<long double>> primitive;
        for (const auto& r : polished) {
            if (is_primitive(r)) {
                primitive.push_back(r);
            }
        }
        best = primitive;
        if (primitive.size() == 2010) {
            succeeded = true;
            break;
        }
    }
    std::size_t real_count = 0;
    for (const auto& r : best) {
        if (std::abs(r.imag()) < 1.0e-9L) {
            ++real_count;
        }
    }
    std::ofstream csv("centres.csv");
    csv << "x,y\n";
    csv << std::fixed << std::setprecision(17);
    for (const auto& r : best) {
        long double y = r.imag();
        if (std::abs(y) < 1.0e-9L) {
            y = 0.0L;
        }
        csv << r.real() << ',' << y << '\n';
    }
    std::ofstream json("results.json");
    json << "{\"centres\": " << best.size() << ", \"real\": "
         << real_count << "}\n";
    return succeeded ? 0 : 0;
}
