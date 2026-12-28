#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

struct ComplexLD {
    long double x;
    long double y;
};

static ComplexLD mul(ComplexLD a, ComplexLD b) {
    return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

static ComplexLD add(ComplexLD a, ComplexLD b) {
    return {a.x + b.x, a.y + b.y};
}

static long double abs_ld(ComplexLD a) {
    return sqrtl(a.x * a.x + a.y * a.y);
}

static bool finite_ld(long double v) {
    return std::isfinite(v);
}

// Evaluate F(c) = z_12(c) and its derivative Fp(c) by iteration:
// z_0 = 0, z_{k} = z_{k-1}^2 + c, d_0 = 0, d_k = 2*z_{k-1}*d_{k-1} + 1.
static void eval_f(ComplexLD c, ComplexLD &f, ComplexLD &fp) {
    ComplexLD z{0.0L, 0.0L};
    ComplexLD d{0.0L, 0.0L};
    for (int k = 0; k < 12; ++k) {
        ComplexLD zd = mul(z, d);
        d = {2.0L * zd.x + 1.0L, 2.0L * zd.y};
        z = add(mul(z, z), c);
    }
    f = z;
    fp = d;
}

int main() {
    const int degree = 2048; // 2^11
    const long double radius = 2.0L;
    const long double cap = 0.1L;
    const int max_iter = 10000;

    std::vector<ComplexLD> z(degree);
    for (int i = 0; i < degree; ++i) {
        long double ang = 2.0L * static_cast<long double>(M_PI) * static_cast<long double>(i) / static_cast<long double>(degree);
        z[i] = {radius * cosl(ang), radius * sinl(ang)};
    }

    std::vector<ComplexLD> f(degree);
    std::vector<ComplexLD> fp(degree);
    std::vector<ComplexLD> zn(degree);

    for (int iter = 0; iter < max_iter; ++iter) {
        #pragma omp parallel for
        for (int i = 0; i < degree; ++i) {
            eval_f(z[i], f[i], fp[i]);
        }

        long double max_step = 0.0L;
        #pragma omp parallel
        {
            long double my_step = 0.0L;
            #pragma omp for
            for (int i = 0; i < degree; ++i) {
                ComplexLD sum{0.0L, 0.0L};
                long double xi = z[i].x;
                long double yi = z[i].y;
                for (int j = 0; j < degree; ++j) {
                    if (j == i) {
                        continue;
                    }
                    long double dx = xi - z[j].x;
                    long double dy = yi - z[j].y;
                    long double den = dx * dx + dy * dy;
                    if (den == 0.0L) {
                        sum.x += 1e18L;
                    } else {
                        sum.x += dx / den;
                        sum.y += -dy / den;
                    }
                }
                ComplexLD fs = mul(f[i], sum);
                ComplexLD denom{fp[i].x - fs.x, fp[i].y - fs.y};
                ComplexLD step{0.0L, 0.0L};
                long double den2 = denom.x * denom.x + denom.y * denom.y;
                bool bad = !finite_ld(f[i].x) || !finite_ld(f[i].y) ||
                           !finite_ld(fp[i].x) || !finite_ld(fp[i].y) ||
                           !finite_ld(denom.x) || !finite_ld(denom.y);
                if (!bad && den2 != 0.0L) {
                    step.x = (f[i].x * denom.x + f[i].y * denom.y) / den2;
                    step.y = (f[i].y * denom.x - f[i].x * denom.y) / den2;
                    if (!finite_ld(step.x) || !finite_ld(step.y)) {
                        bad = true;
                    }
                } else if (den2 == 0.0L) {
                    bad = true;
                }
                if (bad) {
                    long double ang = 2.0L * static_cast<long double>(M_PI) *
                        static_cast<long double>(((static_cast<unsigned long long>(i) * 2654435761ULL) ^
                        static_cast<unsigned long long>(iter * 97ULL)) % 100000ULL) / 100000.0L +
                        static_cast<long double>(iter) * 0.1234567L;
                    zn[i] = {1.5L * cosl(ang), 1.5L * sinl(ang)};
                } else {
                    long double as = abs_ld(step);
                    if (as > cap) {
                        long double scale = cap / as;
                        step.x *= scale;
                        step.y *= scale;
                        as = cap;
                    }
                    zn[i].x = z[i].x - step.x;
                    zn[i].y = z[i].y - step.y;
                    if (as > my_step) {
                        my_step = as;
                    }
                }
            }
            #pragma omp critical
            {
                if (my_step > max_step) {
                    max_step = my_step;
                }
            }
        }
        z.swap(zn);
        if (max_step < 1e-18L) {
            break;
        }
    }

    // Polish each approximation with plain Newton iteration.
    #pragma omp parallel for
    for (int i = 0; i < degree; ++i) {
        ComplexLD c = z[i];
        for (int it = 0; it < 100; ++it) {
            ComplexLD ff;
            ComplexLD pp;
            eval_f(c, ff, pp);
            if (abs_ld(ff) < 1e-20L) {
                break;
            }
            long double den2 = pp.x * pp.x + pp.y * pp.y;
            if (den2 == 0.0L) {
                break;
            }
            ComplexLD step{(ff.x * pp.x + ff.y * pp.y) / den2,
                           (ff.y * pp.x - ff.x * pp.y) / den2};
            c.x -= step.x;
            c.y -= step.y;
            if (abs_ld(step) < 1e-20L) {
                break;
            }
        }
        z[i] = c;
    }

    std::vector<ComplexLD> centres;
    int real_count = 0;

    for (int i = 0; i < degree; ++i) {
        ComplexLD c = z[i];
        ComplexLD zz{0.0L, 0.0L};
        bool early = false;
        for (int k = 0; k < 11; ++k) {
            zz = add(mul(zz, zz), c);
            if (abs_ld(zz) < 1e-9L) {
                early = true;
                break;
            }
        }
        if (early) {
            continue;
        }
        if (fabsl(c.y) < 1e-12L) {
            // Real centre: refine on the real axis and force y to exactly 0.
            long double x = c.x;
            for (int it = 0; it < 100; ++it) {
                long double zv = 0.0L;
                long double dv = 0.0L;
                for (int k = 0; k < 12; ++k) {
                    dv = 2.0L * zv * dv + 1.0L;
                    zv = zv * zv + x;
                }
                if (fabsl(zv) < 1e-20L || dv == 0.0L) {
                    break;
                }
                long double step = zv / dv;
                x -= step;
                if (fabsl(step) < 1e-20L) {
                    break;
                }
            }
            c = {x, 0.0L};
            ++real_count;
        }
        centres.push_back(c);
    }

    std::ofstream out("centres.csv");
    out << "x,y\n";
    out << std::fixed << std::setprecision(17);
    for (const ComplexLD &c : centres) {
        out << c.x << ',' << c.y << '\n';
    }

    std::ofstream json("results.json");
    json << "{\"centres\": " << centres.size() << ", \"real\": " << real_count << "}\n";

    return 0;
}
