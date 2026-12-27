#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr int kLimbs = 5;
constexpr int kFrac = 256;
using Bits = std::array<std::uint64_t, kLimbs>;

// Fixed-point number x, stored as signed two's-complement integer
// V = round(x * 2^256) in 320 bits (kLimbs * 64).
struct Fixed {
    Bits b{};
    bool isZero() const {
        for (std::uint64_t v : b) {
            if (v != 0) return false;
        }
        return true;
    }
    bool isNegative() const { return (b[kLimbs - 1] >> 63) != 0; }
    void negate() {
        for (std::uint64_t &v : b) v = ~v;
        std::uint64_t carry = 1;
        for (std::uint64_t &v : b) {
            std::uint64_t nv = v + carry;
            carry = (nv < v) ? 1 : 0;
            v = nv;
        }
    }
    Bits magnitude() const {
        Bits m = b;
        if (isNegative()) {
            for (std::uint64_t &v : m) v = ~v;
            std::uint64_t carry = 1;
            for (std::uint64_t &v : m) {
                std::uint64_t nv = v + carry;
                carry = (nv < v) ? 1 : 0;
                v = nv;
            }
        }
        return m;
    }
    static Fixed fromInt(std::int64_t v) {
        Fixed r;
        std::uint64_t u = static_cast<std::uint64_t>(v);
        r.b[0] = u << 0;  // placeholder replaced below
        // V = v * 2^256, so only limb 4 may be non-zero for |v| < 2^64.
        r.b.fill(0);
        r.b[kLimbs - 1] = static_cast<std::uint64_t>(v);
        return r;
    }
};

Fixed addFixed(const Fixed &a, const Fixed &b) {
    Fixed r;
    std::uint64_t carry = 0;
    for (int i = 0; i < kLimbs; ++i) {
        __uint128_t s = static_cast<__uint128_t>(a.b[i]) + b.b[i] + carry;
        r.b[i] = static_cast<std::uint64_t>(s);
        carry = static_cast<std::uint64_t>(s >> 64);
    }
    return r;
}

Fixed subFixed(const Fixed &a, const Fixed &b) {
    Fixed nb = b;
    nb.negate();
    return addFixed(a, nb);
}

Fixed mulFixed(const Fixed &a, const Fixed &b) {
    Bits am = a.magnitude();
    Bits bm = b.magnitude();
    std::array<std::uint64_t, 10> prod{};
    prod.fill(0);
    for (int i = 0; i < kLimbs; ++i) {
        std::uint64_t carry = 0;
        for (int j = 0; j < kLimbs; ++j) {
            __uint128_t s = static_cast<__uint128_t>(am[i]) * bm[j] +
                               prod[i + j] + carry;
            prod[i + j] = static_cast<std::uint64_t>(s);
            carry = static_cast<std::uint64_t>(s >> 64);
        }
        int k = i + kLimbs;
        while (carry != 0) {
            __uint128_t s = static_cast<__uint128_t>(prod[k]) + carry;
            prod[k] = static_cast<std::uint64_t>(s);
            carry = static_cast<std::uint64_t>(s >> 64);
            ++k;
        }
    }
    // Shift right by 256 bits (= 4 limbs).
    Fixed r;
    r.b.fill(0);
    for (int i = 0; i < kLimbs; ++i) r.b[i] = prod[i + 4];
    if (a.isNegative() != b.isNegative() && !(r.isZero())) {
        r.negate();
    }
    return r;
}

// Divide a non-negative Fixed by a small positive integer, truncating.
Fixed divSmallNonNeg(const Fixed &a, std::uint64_t d) {
    Bits m = a.magnitude();
    std::uint64_t rem = 0;
    for (int i = kLimbs - 1; i >= 0; --i) {
        __uint128_t cur = (static_cast<__uint128_t>(rem) << 64) | m[i];
        m[i] = static_cast<std::uint64_t>(cur / d);
        rem = static_cast<std::uint64_t>(cur % d);
    }
    Fixed r;
    r.b = m;
    return r;
}

Fixed midpoint(const Fixed &lo, const Fixed &hi) {
    // lo, hi positive: unsigned addition, then shift right by 1.
    Fixed s;
    std::uint64_t carry = 0;
    for (int i = 0; i < kLimbs; ++i) {
        __uint128_t v = static_cast<__uint128_t>(lo.b[i]) + hi.b[i] + carry;
        s.b[i] = static_cast<std::uint64_t>(v);
        carry = static_cast<std::uint64_t>(v >> 64);
    }
    Fixed r;
    r.b.fill(0);
    std::uint64_t carryBit = 0;
    for (int i = kLimbs - 1; i >= 0; --i) {
        r.b[i] = (s.b[i] >> 1) | (carryBit << 63);
        carryBit = s.b[i] & 1ULL;
    }
    return r;
}

long double toLongDouble(const Fixed &a) {
    Bits m = a.magnitude();
    long double v = 0.0L;
    for (int i = kLimbs - 1; i >= 0; --i) {
        v = v * 18446744073709551616.0L + static_cast<long double>(m[i]);
    }
    v *= ldexpl(1.0L, -kFrac);
    if (a.isNegative() && !a.isZero()) v = -v;
    return v;
}

std::string decimal30(const Fixed &a) {
    // a is assumed non-negative.
    std::string out;
    std::uint64_t intPart = a.b[kLimbs - 1];  // V >> 256
    out += std::to_string(intPart);
    out += '.';
    std::array<std::uint64_t, 4> rem{};
    for (int i = 0; i < 4; ++i) rem[i] = a.b[i];
    std::array<int, 31> digits{};
    for (int d = 0; d < 31; ++d) {
        std::array<std::uint64_t, 5> tmp{};
        tmp.fill(0);
        std::uint64_t carry = 0;
        for (int i = 0; i < 4; ++i) {
            __uint128_t v = static_cast<__uint128_t>(rem[i]) * 10 + carry;
            tmp[i] = static_cast<std::uint64_t>(v);
            carry = static_cast<std::uint64_t>(v >> 64);
        }
        tmp[4] = carry;
        digits[d] = static_cast<int>(tmp[4]);
        for (int i = 0; i < 4; ++i) rem[i] = tmp[i];
    }
    int idx = 29;
    if (digits[30] >= 5) {
        ++digits[idx];
        while (digits[idx] == 10 && idx > 0) {
            digits[idx] = 0;
            --idx;
            ++digits[idx];
        }
        if (digits[idx] == 10) {
            // carry into integer part
            ++intPart;
            out = std::to_string(intPart) + '.';
            for (int i = 0; i < 30; ++i) out += static_cast<char>('0' + digits[i]);
            return out;
        }
    }
    for (int i = 0; i < 30; ++i) out += static_cast<char>('0' + digits[i]);
    return out;
}

Fixed iterateF(const Fixed &a, int steps) {
    Fixed x;  // zero
    Fixed one = Fixed::fromInt(1);
    for (int i = 0; i < steps; ++i) {
        Fixed x2 = mulFixed(x, x);
        Fixed x4 = mulFixed(x2, x2);
        x = subFixed(one, mulFixed(a, x4));
    }
    return x;
}

// Find the next root of F_n above prev, using scanning then bisection.
Fixed findNextRoot(const Fixed &prev, const Fixed &prevPrev, int n) {
    int steps = 1 << n;
    Fixed step;
    if (n == 2) {
        step = divSmallNonNeg(Fixed::fromInt(1), 1024);
    } else {
        Fixed gap = subFixed(prev, prevPrev);
        step = divSmallNonNeg(gap, 100);
    }
    Fixed lo = addFixed(prev, step);
    Fixed fLo = iterateF(lo, steps);
    Fixed hi = lo;
    Fixed fHi = fLo;
    while (true) {
        hi = addFixed(lo, step);
        fHi = iterateF(hi, steps);
        if (fLo.isZero() || fHi.isZero() || (fLo.isNegative() != fHi.isNegative())) {
            break;
        }
        lo = hi;
        fLo = fHi;
    }
    // Bisection: keep fLo and fHi of opposite signs (or zero).
    for (int iter = 0; iter < 220; ++iter) {
        Fixed mid = midpoint(lo, hi);
        if (mid.isZero() || mid.b == lo.b || mid.b == hi.b) break;
        Fixed fm = iterateF(mid, steps);
        if (fm.isZero()) {
            lo = mid;
            hi = mid;
            break;
        }
        if (fm.isNegative() == fLo.isNegative()) {
            lo = mid;
            fLo = fm;
        } else {
            hi = mid;
            fHi = fm;
        }
    }
    return midpoint(lo, hi);
}

}  // namespace

int main() {
    std::vector<Fixed> a(11);
    a[1] = Fixed::fromInt(1);
    for (int n = 2; n <= 10; ++n) {
        Fixed prevPrev = (n >= 3) ? a[n - 2] : a[1];  // not used for n=2
        // For n=2 the step does not need prevPrev.
        a[n] = findNextRoot(a[n - 1], prevPrev, n);
        std::cerr << "n=" << n << " a=" << decimal30(a[n]) << "\n";
    }

    std::vector<long double> av(11);
    for (int n = 1; n <= 10; ++n) av[n] = toLongDouble(a[n]);
    std::vector<long double> delta(11, 0.0L);
    for (int n = 3; n <= 10; ++n) {
        delta[n] = (av[n - 1] - av[n - 2]) / (av[n] - av[n - 1]);
    }

    // Extrapolations (Aitken acceleration on the last three values).
    long double d10 = av[10] - av[9];
    long double d9 = av[9] - av[8];
    long double limitA = av[10] - d10 * d10 / (d10 - d9);
    long double deltaLimit = delta[10] -
        (delta[10] - delta[9]) * (delta[10] - delta[9]) /
            (delta[10] - 2.0L * delta[9] + delta[8]);

    {
        std::ofstream out("steps.csv");
        out << "n,a,delta\n";
        for (int n = 1; n <= 10; ++n) {
            out << n << ',' << decimal30(a[n]) << ',';
            if (n <= 2) {
                out << "0\n";
            } else {
                out << std::fixed << std::setprecision(15) << static_cast<double>(delta[n])
                    << "\n";
            }
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"delta\": " << std::fixed << std::setprecision(15)
            << static_cast<double>(deltaLimit)
            << ", \"limit\": " << std::fixed << std::setprecision(15)
            << static_cast<double>(limitA) << "}\n";
    }
    return 0;
}
