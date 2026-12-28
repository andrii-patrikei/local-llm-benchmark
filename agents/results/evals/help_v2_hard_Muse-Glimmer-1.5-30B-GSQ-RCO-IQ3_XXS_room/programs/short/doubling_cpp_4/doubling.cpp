#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

typedef __float128 Real;

static Real fourth_root(Real x) {
    if (x == 0) return 0;
    Real y = (Real)sqrtl(sqrtl((long double)x));
    for (int i = 0; i < 5; ++i) y = (3 * y + x / (y * y * y)) / 4;
    return y;
}

static std::vector<int> make_signs(int n) {
    std::vector<int> s = {0, 1};
    for (int k = 2; k <= n; ++k) {
        std::vector<int> second = s;
        second[0] = (k % 2 == 0 ? -1 : 1);
        s.insert(s.end(), second.begin(), second.end());
    }
    return s;
}

// Backward iteration: y_M = 0, y_{k-1} = sign_{k-1} * ((1 - y_k)/a)^{1/4}.
// Returns y_1. Returns false if some (1 - y_k) is negative.
static bool backward_y1(Real a, const std::vector<int> &signs, Real &out) {
    Real y = 0;
    for (int k = (int)signs.size(); k > 1; --k) {
        Real val = (1 - y) / a;
        if (val < 0) return false;
        y = (Real)signs[k - 1] * fourth_root(val);
    }
    out = y;
    return true;
}

static std::string format_decimal(Real x, int digits) {
    long long int_part = (long long)(x / 1);
    Real frac = x - (Real)int_part;
    std::string out = std::to_string(int_part);
    out.push_back('.');
    for (int i = 0; i < digits; ++i) {
        frac *= 10;
        long long d = (long long)(frac / 1);
        if (d < 0) d = 0;
        if (d > 9) d = 9;
        out.push_back((char)('0' + d));
        frac -= (Real)d;
    }
    return out;
}

int main() {
    const int NMAX = 15;
    std::vector<Real> a(NMAX + 1, 0);
    a[1] = 1;
    Real prev = 1;
    Real prev2 = 0;
    for (int n = 2; n <= NMAX; ++n) {
        Real lo = (n == 2 ? (Real)1.5 : prev + (prev - prev2) / 100);
        Real hi = (n == 2 ? (Real)1.6 : prev + (prev - prev2) / 2);
        std::vector<int> signs = make_signs(n);
        Real out;
        while (!backward_y1(lo, signs, out)) lo = prev + (lo - prev) * 2;
        while (!backward_y1(hi, signs, out)) hi = prev + (hi - prev) / 2;
        Real flo, fhi;
        if (!backward_y1(lo, signs, flo) || !backward_y1(hi, signs, fhi)) return 1;
        flo -= 1;
        fhi -= 1;
        if ((flo < 0) == (fhi < 0)) return 1;
        for (int it = 0; it < 220; ++it) {
            Real m = (lo + hi) / 2;
            Real fm;
            if (!backward_y1(m, signs, fm)) {
                lo = m;
                continue;
            }
            fm -= 1;
            if ((flo < 0) == (fm < 0)) {
                lo = m;
                flo = fm;
            } else {
                hi = m;
            }
            if (hi - lo < (Real)1e-35) break;
        }
        Real v = (lo + hi) / 2;
        prev2 = prev;
        prev = v;
        a[n] = v;
    }

    std::vector<Real> delta(NMAX + 1, 0);
    for (int n = 3; n <= NMAX; ++n) {
        delta[n] = (a[n - 1] - a[n - 2]) / (a[n] - a[n - 1]);
    }

    // Extrapolate the delta limit from the last three deltas, assuming
    // the differences shrink geometrically.
    Real q = (delta[14] - delta[15]) / (delta[13] - delta[14]);
    Real delta_limit = delta[15] - (delta[14] - delta[15]) * q / (1 - q);
    Real inc_last = a[NMAX] - a[NMAX - 1];
    Real limit = a[NMAX] + inc_last / (delta_limit - 1);

    std::ofstream out("steps.csv");
    out << "n,a,delta\n";
    for (int n = 1; n <= 10; ++n) {
        out << n << ',' << format_decimal(a[n], 30) << ',';
        if (n <= 2) out << '0';
        else out << format_decimal(delta[n], 20);
        out << '\n';
    }
    out.close();

    std::ofstream res("results.json");
    res << "{\"delta\": " << format_decimal(delta_limit, 12)
        << ", \"limit\": " << format_decimal(limit, 15) << "}\n";
    res.close();
    return 0;
}
