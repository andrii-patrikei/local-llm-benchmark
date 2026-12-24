// The road into chaos in numbers of 128 bits (34 digits). The library that prints them is not in the compile line, so they are printed by hand.
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

typedef __float128 Real;

Real after(Real a, long steps) {                          // x after so many steps from x = 0
    Real x = 0;
    for (long n = 0; n < steps; ++n) x = 1 - a * (x * x) * (x * x);
    return x;
}
std::string text(Real v, int places) {
    std::string s = v < 0 ? "-" : "";
    if (v < 0) v = -v;
    const long whole = (long)v;
    s += std::to_string(whole) + ".";
    for (v -= whole; places > 0; --places) { v *= 10; const int digit = (int)v; s += (char)('0' + digit); v -= digit; }
    return s;
}

int main() {
    std::vector<Real> a = {0, 1};                         // a[0] only says how far to look for a[2]
    for (int n = 2; n <= 10; ++n) {
        const long steps = 1L << n;
        const Real gap = (a[(size_t)n - 1] - a[(size_t)n - 2]) / 100;
        Real low = a[(size_t)n - 1] + gap, high = low + gap;
        const bool sign = after(low, steps) > 0;
        while ((after(high, steps) > 0) == sign) { low = high; high += gap; }       // the first zero above the last one
        for (int i = 0; i < 115; ++i) { const Real middle = (low + high) / 2; ((after(middle, steps) > 0) == sign ? low : high) = middle; }
        a.push_back((low + high) / 2);
    }
    std::vector<Real> delta(11, 0);
    std::ofstream out("steps.csv");
    out << "n,a,delta\n";
    for (size_t n = 1; n <= 10; ++n) {
        if (n > 2) delta[n] = (a[n - 1] - a[n - 2]) / (a[n] - a[n - 1]);
        out << n << "," << text(a[n], 32) << "," << text(delta[n], 20) << "\n";
    }
    // the differences of delta shrink by nearly the same factor each time, so the rest of the way is a geometric series
    const Real p = delta[9] - delta[8], q = delta[10] - delta[9], best = delta[10] + q * q / (p - q);
    std::ofstream("results.json") << "{\"delta\": " << text(best, 15) << ", \"limit\": " << text(a[10] + (a[10] - a[9]) / (best - 1), 18) << "}\n";
}
