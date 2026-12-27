#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

// Fixed-point decimal arithmetic: value = sign * magnitude / 10^63,
// magnitude stored in base 10^9 limbs, little-endian.
constexpr int LIMBS = 8;
constexpr int SCALE_EXP = 63;

struct Fixed {
    int sign = 0; // -1, 0, +1
    std::array<std::uint32_t, LIMBS> m{};
};

bool isZeroMag(const std::array<std::uint32_t, LIMBS>& m) {
    for (auto v : m) if (v != 0) return false;
    return true;
}

int cmpMag(const std::array<std::uint32_t, LIMBS>& a,
           const std::array<std::uint32_t, LIMBS>& b) {
    for (int i = LIMBS - 1; i >= 0; --i) {
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    }
    return 0;
}

std::array<std::uint32_t, LIMBS> addMag(const std::array<std::uint32_t, LIMBS>& a,
                                        const std::array<std::uint32_t, LIMBS>& b) {
    std::array<std::uint32_t, LIMBS> r{};
    std::uint64_t carry = 0;
    for (int i = 0; i < LIMBS; ++i) {
        std::uint64_t s = static_cast<std::uint64_t>(a[i]) + b[i] + carry;
        r[i] = static_cast<std::uint32_t>(s % 1000000000ULL);
        carry = s / 1000000000ULL;
    }
    return r;
}

// requires a >= b in magnitude
std::array<std::uint32_t, LIMBS> subMag(const std::array<std::uint32_t, LIMBS>& a,
                                        const std::array<std::uint32_t, LIMBS>& b) {
    std::array<std::uint32_t, LIMBS> r{};
    std::int64_t borrow = 0;
    for (int i = 0; i < LIMBS; ++i) {
        std::int64_t d = static_cast<std::int64_t>(a[i]) - static_cast<std::int64_t>(b[i]) - borrow;
        if (d < 0) { d += 1000000000; borrow = 1; } else { borrow = 0; }
        r[i] = static_cast<std::uint32_t>(d);
    }
    return r;
}

std::array<std::uint32_t, LIMBS> divMagSmall(const std::array<std::uint32_t, LIMBS>& a,
                                             std::uint32_t d) {
    std::array<std::uint32_t, LIMBS> r{};
    std::uint64_t rem = 0;
    for (int i = LIMBS - 1; i >= 0; --i) {
        std::uint64_t cur = rem * 1000000000ULL + a[i];
        r[i] = static_cast<std::uint32_t>(cur / d);
        rem = cur % d;
    }
    return r;
}

Fixed makeFixed(int sign, std::array<std::uint32_t, LIMBS> m) {
    Fixed f;
    if (isZeroMag(m)) { f.sign = 0; f.m = {}; }
    else { f.sign = sign; f.m = m; }
    return f;
}

Fixed negFixed(const Fixed& a) {
    Fixed r = a; if (r.sign != 0) r.sign = -r.sign; return r;
}

Fixed addFixed(const Fixed& a, const Fixed& b) {
    if (a.sign == 0) return b;
    if (b.sign == 0) return a;
    if (a.sign == b.sign) return makeFixed(a.sign, addMag(a.m, b.m));
    int c = cmpMag(a.m, b.m);
    if (c == 0) return Fixed{};
    if (c > 0) return makeFixed(a.sign, subMag(a.m, b.m));
    return makeFixed(b.sign, subMag(b.m, a.m));
}

Fixed subFixed(const Fixed& a, const Fixed& b) { return addFixed(a, negFixed(b)); }

Fixed mulFixed(const Fixed& a, const Fixed& b) {
    if (a.sign == 0 || b.sign == 0) return Fixed{};
    std::array<std::uint64_t, 2 * LIMBS> acc{};
    for (int i = 0; i < LIMBS; ++i) {
        if (a.m[i] == 0) continue;
        for (int j = 0; j < LIMBS; ++j) {
            if (b.m[j] == 0) continue;
            acc[i + j] += static_cast<std::uint64_t>(a.m[i]) * static_cast<std::uint64_t>(b.m[j]);
        }
    }
    std::array<std::uint64_t, 2 * LIMBS> norm{};
    std::uint64_t carry = 0;
    for (int i = 0; i < 2 * LIMBS; ++i) {
        std::uint64_t v = acc[i] + carry;
        norm[i] = v % 1000000000ULL;
        carry = v / 1000000000ULL;
    }
    std::array<std::uint32_t, LIMBS> r{};
    // Product of scaled magnitudes must be divided by 10^63 (7 limbs).
    for (int i = 0; i < LIMBS; ++i) r[i] = static_cast<std::uint32_t>(norm[i + SCALE_EXP / 9]);
    return makeFixed(a.sign * b.sign, r);
}

Fixed mulSmall(const Fixed& a, std::uint32_t k) {
    if (a.sign == 0 || k == 0) return Fixed{};
    std::array<std::uint32_t, LIMBS> r{};
    std::uint64_t carry = 0;
    for (int i = 0; i < LIMBS; ++i) {
        std::uint64_t v = static_cast<std::uint64_t>(a.m[i]) * k + carry;
        r[i] = static_cast<std::uint32_t>(v % 1000000000ULL);
        carry = v / 1000000000ULL;
    }
    return makeFixed(a.sign, r);
}

Fixed divSmall(const Fixed& a, std::uint32_t d) {
    if (a.sign == 0) return Fixed{};
    return makeFixed(a.sign, divMagSmall(a.m, d));
}

Fixed fromString(const std::string& s) {
    int sign = 1;
    std::size_t i = 0;
    if (i < s.size() && (s[i] == '-' || s[i] == '+')) { if (s[i] == '-') sign = -1; ++i; }
    Fixed val{};
    int fracDigits = 0;
    bool inFrac = false;
    for (; i < s.size(); ++i) {
        if (s[i] == '.') { inFrac = true; continue; }
        if (s[i] < '0' || s[i] > '9') continue;
        if (inFrac) ++fracDigits;
        std::array<std::uint32_t, LIMBS> dm{};
        dm[SCALE_EXP / 9] = static_cast<std::uint32_t>(s[i] - '0');
        val = addFixed(mulSmall(val, 10), makeFixed(1, dm));
    }
    for (int k = 0; k < fracDigits; ++k) val = divSmall(val, 10);
    if (val.sign != 0) val.sign = sign;
    return val;
}

Fixed oneFixed() {
    Fixed f; f.sign = 1; f.m = {}; f.m[SCALE_EXP / 9] = 1; return f;
}

Fixed midpoint(const Fixed& a, const Fixed& b) { return divSmall(addFixed(a, b), 2); }

long double toLongDouble(const Fixed& a) {
    if (a.sign == 0) return 0.0L;
    long double v = 0.0L;
    for (int i = LIMBS - 1; i >= 0; --i) {
        v = v * 1000000000.0L + static_cast<long double>(a.m[i]);
    }
    // v is magnitude; divide by 10^63
    long double scale = 1.0L;
    for (int k = 0; k < SCALE_EXP; ++k) scale *= 10.0L;
    return static_cast<long double>(a.sign) * v / scale;
}

// Print with P decimal places, rounding to nearest.
std::string toDecimalString(const Fixed& a, int places) {
    if (a.sign == 0) {
        return std::string("0.") + std::string(static_cast<std::size_t>(places), '0');
    }
    int shift = SCALE_EXP - places; // divide magnitude by 10^shift
    // Divide magnitude by 10^shift limb by limb.
    std::array<std::uint32_t, LIMBS> q{};
    // Determine first dropped digit by repeated division by 10.
    std::array<std::uint32_t, LIMBS> c2 = a.m;
    int firstDropped = 0;
    for (int k = 0; k < shift; ++k) {
        std::uint64_t r = 0;
        for (int i = LIMBS - 1; i >= 0; --i) {
            std::uint64_t v = r * 1000000000ULL + c2[i];
            c2[i] = static_cast<std::uint32_t>(v / 10);
            r = v % 10;
        }
        if (k == 0) firstDropped = static_cast<int>(r);
    }
    q = c2;
    if (firstDropped >= 5) {
        // increment q by 1
        std::uint64_t carry = 1;
        for (int i = 0; i < LIMBS && carry; ++i) {
            std::uint64_t v = static_cast<std::uint64_t>(q[i]) + carry;
            q[i] = static_cast<std::uint32_t>(v % 1000000000ULL);
            carry = v / 1000000000ULL;
        }
    }
    // q is integer representing value * 10^places.
    std::string digits;
    // Most significant non-zero limb
    int top = LIMBS - 1;
    while (top > 0 && q[top] == 0) --top;
    digits = std::to_string(q[top]);
    for (int i = top - 1; i >= 0; --i) {
        std::string part = std::to_string(q[i]);
        digits += std::string(9 - part.size(), '0') + part;
    }
    // Ensure total digits at least places+1 (for values >=1) or pad.
    if (static_cast<int>(digits.size()) <= places) {
        digits = std::string(static_cast<std::size_t>(places + 1 - digits.size()), '0') + digits;
    }
    std::string intPart = digits.substr(0, digits.size() - static_cast<std::size_t>(places));
    std::string fracPart = digits.substr(digits.size() - static_cast<std::size_t>(places));
    std::string out;
    if (a.sign < 0) out += '-';
    out += intPart + '.' + fracPart;
    return out;
}

int evalSign(const Fixed& a, int n) {
    Fixed x{};
    int steps = 1 << n;
    Fixed one = oneFixed();
    for (int k = 0; k < steps; ++k) {
        Fixed x2 = mulFixed(x, x);
        Fixed x4 = mulFixed(x2, x2);
        Fixed term = mulFixed(a, x4);
        x = subFixed(one, term);
    }
    return x.sign;
}

} // namespace

int main() {
    std::vector<Fixed> avals(11);
    avals[1] = fromString("1");
    for (int n = 2; n <= 10; ++n) {
        Fixed step;
        if (n == 2) step = fromString("0.001");
        else step = divSmall(subFixed(avals[n - 1], avals[n - 2]), 1000);
        Fixed cur = addFixed(avals[n - 1], step);
        int prevSign = evalSign(cur, n);
        Fixed lo = cur;
        // Scan upward until sign change.
        for (int iter = 0; iter < 20000; ++iter) {
            Fixed next = addFixed(cur, step);
            int s = evalSign(next, n);
            if (s == 0) { lo = next; break; }
            if (prevSign != 0 && s != prevSign) { lo = cur; break; }
            cur = next;
            prevSign = s;
        }
        Fixed hi = addFixed(lo, step);
        // If lo was a zero, hi is next point; bracket still valid if sign differs.
        // Bisect.
        int loSign = evalSign(lo, n);
        if (loSign == 0) {
            avals[n] = lo;
        } else {
            for (int iter = 0; iter < 120; ++iter) {
                Fixed mid = midpoint(lo, hi);
                if (cmpMag(mid.m, lo.m) == 0 && mid.sign == lo.sign) break;
                if (cmpMag(mid.m, hi.m) == 0 && mid.sign == hi.sign) break;
                int ms = evalSign(mid, n);
                if (ms == 0) { lo = mid; hi = mid; break; }
                if (ms == loSign) { lo = mid; loSign = ms; }
                else { hi = mid; }
            }
            avals[n] = midpoint(lo, hi);
        }
    }

    std::vector<long double> ld(11);
    for (int n = 1; n <= 10; ++n) ld[n] = toLongDouble(avals[n]);
    std::vector<long double> delta(11, 0.0L);
    for (int n = 3; n <= 10; ++n) {
        delta[n] = (ld[n - 1] - ld[n - 2]) / (ld[n] - ld[n - 1]);
    }

    // Extrapolate delta limit using geometric convergence of the last deltas.
    long double deltaLimit = delta[10];
    long double d2 = delta[9] - delta[8];
    long double d3 = delta[10] - delta[9];
    if (d2 != 0.0L) {
        long double q = d3 / d2;
        if (q > 0.0L && q < 1.0L) {
            deltaLimit = delta[10] + d3 * q / (1.0L - q);
        }
    }
    long double limitA = ld[10] + (ld[10] - ld[9]) / (deltaLimit - 1.0L);

    {
        std::ofstream out("steps.csv");
        out << "n,a,delta\n";
        out << std::setprecision(15) << std::fixed;
        for (int n = 1; n <= 10; ++n) {
            out << n << ',' << toDecimalString(avals[n], 30) << ',';
            if (n <= 2) out << "0\n";
            else out << std::setprecision(15) << std::fixed << static_cast<double>(delta[n]) << '\n';
            out << std::setprecision(15) << std::fixed;
        }
    }
    {
        std::ofstream out("results.json");
        out << std::setprecision(10) << std::fixed;
        out << "{\"delta\": " << static_cast<double>(deltaLimit) << ", \"limit\": ";
        out << std::setprecision(15) << std::fixed << static_cast<double>(limitA) << "}\n";
    }
    return 0;
}
