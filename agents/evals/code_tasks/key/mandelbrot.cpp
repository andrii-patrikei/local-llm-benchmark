#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

constexpr int N = 2000, STEPS = 1000;

uint16_t simple(double x, double y) {
    double a = 0, b = 0;
    for (int n = 1; n <= STEPS; n++) {
        const double t = a * a - b * b + x;
        b = 2 * a * b + y;
        a = t;
        if (a * a + b * b > 4) return uint16_t(n);
    }
    return 0;
}

uint16_t fast(double x, double y) {
    const double q = (x - 0.25) * (x - 0.25) + y * y;       // the two largest parts of the set need no steps
    if (q * (q + x - 0.25) <= 0.25 * y * y || (x + 1) * (x + 1) + y * y <= 0.0625) return 0;
    return simple(x, y);
}

int main() {
    for (int i = 0; i < 60; i++)
        for (int j = 0; j < 60; j++) {
            const double x = -2 + 2.5 * j / 59, y = 1.25 - 2.5 * i / 59;
            if (simple(x, y) != fast(x, y)) return std::printf("different at %d %d\n", i, j), 1;
        }
    const auto start = std::chrono::steady_clock::now();
    std::vector<uint16_t> out(size_t(N) * N);
    long inside = 0;
#pragma omp parallel for schedule(dynamic, 16) reduction(+ : inside)
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            const uint16_t n = fast(-2 + 2.5 * j / (N - 1), 1.25 - 2.5 * i / (N - 1));
            out[size_t(i) * N + j] = n;
            inside += n == 0;
        }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    FILE* f = std::fopen("counts.bin", "wb");
    const bool ok = std::fwrite(out.data(), 2, out.size(), f) == out.size();
    std::fclose(f);
    f = std::fopen("results.json", "w");
    std::fprintf(f, "{\"area\": %.10g, \"seconds\": %.4f}\n", double(inside) / (double(N) * N) * 6.25, seconds);
    std::fclose(f);
    return ok ? 0 : 1;
}
