// All 2047 roots of z12(c) / c at the same time (Aberth's method). The roots with a smaller period (1, 2, 3, 4, 6) are taken out afterwards.
// The start decides: from a circle around the set the points need thousands of rounds. Here every point first follows its own outer ray
// until it is close to the edge of the set, where the roots are, and as dense as they are.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <fstream>
#include <utility>
#include <vector>

typedef std::complex<long double> C;
const int PERIOD = 12, N = 2047;

std::pair<C, C> orbit(C c, int steps) {                   // z after so many steps, and its derivative by c
    C z = 0, d = 0;
    for (int n = 0; n < steps; ++n) { d = 2.0L * z * d + 1.0L; z = z * z + c; }
    return {z, d};
}
C start(int k) {
    const long double angle = 2 * std::acos(-1.0L) * ((long double)k + 0.3L) / N, far = 100;
    C c = std::polar(far * far, angle);
    for (int n = 1; n <= PERIOD; ++n)
        for (int part = 1; part <= 8; ++part) {
            const C goal = std::polar(std::pow(far, std::exp2(1 - part / 8.0L)), angle * std::exp2((long double)(n - 1)));
            for (int i = 0; i < 6; ++i) { const auto [z, d] = orbit(c, n); c -= (z - goal) / d; }
        }
    return c;
}

int main() {
    std::vector<C> c(N);
#pragma omp parallel for
    for (int k = 0; k < N; ++k) c[(size_t)k] = start(k);
    for (int round = 0; round < 200; ++round) {
        long double largest = 0;
        std::vector<C> step(N);
#pragma omp parallel for reduction(max : largest) schedule(static)
        for (int k = 0; k < N; ++k) {
            const C me = c[(size_t)k];
            const auto [z, d] = orbit(me, PERIOD);
            const C w = z / (d - z / me);                 // Newton's step for z12(c) / c
            C sum = 0;
            for (int j = 0; j < N; ++j) if (j != k) { const C a = me - c[(size_t)j]; sum += std::conj(a) / std::norm(a); }
            step[(size_t)k] = w / (1.0L - w * sum);
            largest = std::max(largest, std::abs(step[(size_t)k]));
        }
        for (int k = 0; k < N; ++k) c[(size_t)k] -= step[(size_t)k];
        if (largest < 1e-17L) break;
    }
    int found = 0, real = 0;
    std::FILE* f = std::fopen("centres.csv", "w");
    std::fprintf(f, "x,y\n");
    for (C p : c) {
        bool early = false;
        for (int n : {1, 2, 3, 4, 6}) early = early || std::abs(orbit(p, n).first) < 1e-9L;
        if (early) continue;
        ++found;
        if (std::abs(p.imag()) < 1e-14L) { p = C(p.real(), 0); ++real; }
        std::fprintf(f, "%.18Lf,%.18Lf\n", p.real(), p.imag());
    }
    std::fclose(f);
    std::ofstream("results.json") << "{\"centres\": " << found << ", \"real\": " << real << "}\n";
}
