#include <cstdint>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <vector>
#include <cmath>

// Fixed-point signed values: value = sign * mag * 2^{-224}, mag is 8 limbs of 32 bits.
struct Fixed {
    bool neg = false;
    std::uint32_t m[8] = {};
};

static int cmpMag(const Fixed& a, const Fixed& b) {
    for (int i = 7; i >= 0; --i) {
        if (a.m[i] != b.m[i]) return a.m[i] > b.m[i] ? 1 : -1;
    }
    return 0;
}
static bool isZero(const Fixed& a) {
    for (int i = 0; i < 8; ++i) if (a.m[i] != 0) return false;
    return true;
}
static Fixed addPos(const Fixed& a, const Fixed& b) {
    Fixed r; r.neg = false;
    std::uint64_t carry = 0;
    for (int i = 0; i < 8; ++i) {
        std::uint64_t s = static_cast<std::uint64_t>(a.m[i]) + b.m[i] + carry;
        r.m[i] = static_cast<std::uint32_t>(s & 0xffffffffULL);
        carry = s >> 32;
    }
    return r;
}
static Fixed subPos(const Fixed& a, const Fixed& b) { // a >= b, both non-negative mag
    Fixed r; r.neg = false;
    std::int64_t borrow = 0;
    for (int i = 0; i < 8; ++i) {
        std::int64_t d = static_cast<std::int64_t>(a.m[i]) - static_cast<std::int64_t>(b.m[i]) - borrow;
        if (d < 0) { d += (std::int64_t(1) << 32); borrow = 1; } else borrow = 0;
        r.m[i] = static_cast<std::uint32_t>(d);
    }
    return r;
}
static Fixed shiftRightBits(const Fixed& a, int bits) {
    Fixed r; r.neg = a.neg;
    int limbShift = bits / 32;
    int bitShift = bits % 32;
    for (int i = 0; i < 8; ++i) {
        int src = i + limbShift;
        std::uint32_t v = 0;
        if (src < 8) {
            v = a.m[src] >> bitShift;
            if (bitShift && src + 1 < 8) v |= a.m[src + 1] << (32 - bitShift);
        }
        r.m[i] = v;
    }
    return r;
}
static Fixed mulFixed(const Fixed& a, const Fixed& b) {
    std::uint32_t prod[16] = {};
    for (int i = 0; i < 8; ++i) {
        std::uint64_t carry = 0;
        for (int j = 0; j < 8; ++j) {
            std::uint64_t cur = static_cast<std::uint64_t>(prod[i + j]) + static_cast<std::uint64_t>(a.m[i]) * b.m[j] + carry;
            prod[i + j] = static_cast<std::uint32_t>(cur & 0xffffffffULL);
            carry = cur >> 32;
        }
        prod[i + 8] = static_cast<std::uint32_t>(carry);
    }
    Fixed r; r.neg = (a.neg != b.neg);
    for (int i = 0; i < 8; ++i) r.m[i] = prod[i + 7]; // shift right 224 bits = 7 limbs
    return r;
}
static Fixed oneMinus(const Fixed& p) {
    Fixed one; one.neg = false; one.m[7] = 1; // 2^224
    int c = cmpMag(p, one);
    if (c <= 0) {
        Fixed r = subPos(one, p); r.neg = false; return r;
    } else {
        Fixed r = subPos(p, one); r.neg = true; return r;
    }
}
static int signOf(const Fixed& a) {
    if (isZero(a)) return 0;
    return a.neg ? -1 : 1;
}
static Fixed orbitValue(const Fixed& a, int steps) {
    Fixed x; // zero
    for (int i = 0; i < steps; ++i) {
        Fixed x2 = mulFixed(x, x);
        Fixed x4 = mulFixed(x2, x2);
        Fixed prod = mulFixed(a, x4);
        x = oneMinus(prod);
    }
    return x;
}
static Fixed midpoint(const Fixed& lo, const Fixed& hi) {
    Fixed s = addPos(lo, hi);
    return shiftRightBits(s, 1);
}
static Fixed divideBy100() {
    // (1 << 224) / 100, truncated, as Fixed (positive)
    std::uint32_t q[8] = {};
    std::uint64_t rem = 0;
    for (int i = 7; i >= 0; --i) {
        std::uint64_t cur = (rem << 32) | static_cast<std::uint64_t>((i == 7) ? 1u : 0u);
        q[i] = static_cast<std::uint32_t>(cur / 100);
        rem = cur % 100;
    }
    Fixed r; r.neg = false;
    for (int i = 0; i < 8; ++i) r.m[i] = q[i];
    return r;
}
static long double magToLongDouble(const Fixed& a) {
    long double v = 0.0L;
    for (int i = 0; i < 8; ++i) {
        v += static_cast<long double>(a.m[i]) * std::ldexp(1.0L, 32 * i);
    }
    return v;
}
static long double fixedToLongDouble(const Fixed& a) {
    long double v = magToLongDouble(a) * std::ldexp(1.0L, -224);
    return a.neg ? -v : v;
}
// Decimal string with exactly 30 places after the point, rounded to nearest.
static std::string format30(const Fixed& a) {
    // Compute Q = round(mag * 10^30 / 2^224). Work with big integer of 20 limbs.
    std::uint32_t p[20] = {};
    for (int i = 0; i < 8; ++i) p[i] = a.m[i];
    for (int rep = 0; rep < 30; ++rep) {
        std::uint64_t carry = 0;
        for (int i = 0; i < 20; ++i) {
            std::uint64_t cur = static_cast<std::uint64_t>(p[i]) * 10ULL + carry;
            p[i] = static_cast<std::uint32_t>(cur & 0xffffffffULL);
            carry = cur >> 32;
        }
    }
    // Add half of denominator 2^223: bit 223
    {
        int limb = 223 / 32; int bit = 223 % 32;
        std::uint64_t carry = static_cast<std::uint64_t>(1) << bit;
        // add carry into p starting at limb
        std::uint64_t c = carry;
        int idx = limb;
        while (c != 0 && idx < 20) {
            std::uint64_t cur = static_cast<std::uint64_t>(p[idx]) + c;
            p[idx] = static_cast<std::uint32_t>(cur & 0xffffffffULL);
            c = cur >> 32;
            ++idx;
        }
    }
    // Shift right 224 bits = 7 limbs
    std::uint32_t q[13] = {};
    for (int i = 0; i < 13; ++i) q[i] = (i + 7 < 20) ? p[i + 7] : 0u;
    // Convert q to decimal digits by repeated division by 10
    std::vector<unsigned int> digits;
    std::uint32_t work[13];
    for (int i = 0; i < 13; ++i) work[i] = q[i];
    while (true) {
        bool allZero = true;
        for (int i = 0; i < 13; ++i) if (work[i] != 0) allZero = false;
        if (allZero) break;
        std::uint64_t rem = 0;
        for (int i = 12; i >= 0; --i) {
            std::uint64_t cur = (rem << 32) | work[i];
            work[i] = static_cast<std::uint32_t>(cur / 10);
            rem = cur % 10;
        }
        digits.push_back(static_cast<unsigned int>(rem));
    }
    if (digits.empty()) digits.push_back(0);
    // Q has integer part + 30 fractional digits; total digits should be <=31
    std::string s;
    while (digits.size() < 31) digits.push_back(0); // leading zeros for fraction padding handled below
    // digits are little-endian; most significant index = digits.size()-1
    int total = static_cast<int>(digits.size());
    // Last 30 digits are the fractional part; the rest (at least one) is the integer part.
    for (int i = total - 1; i >= 30; --i) s.push_back(static_cast<char>('0' + digits[i]));
    s.push_back('.');
    for (int i = 29; i >= 0; --i) s.push_back(static_cast<char>('0' + digits[i]));
    return s;
}

static Fixed findRoot(int steps, const Fixed& prev, const Fixed& step) {
    Fixed lo = addPos(prev, step);
    int slo = signOf(orbitValue(lo, steps));
    Fixed hi = addPos(lo, step);
    int shi = signOf(orbitValue(hi, steps));
    while (shi == slo) {
        lo = hi; slo = shi;
        hi = addPos(lo, step);
        shi = signOf(orbitValue(hi, steps));
    }
    // bracket (lo, hi), sign changes
    for (int it = 0; it < 140; ++it) {
        Fixed mid = midpoint(lo, hi);
        if (isZero(mid) || cmpMag(mid, lo) == 0 || cmpMag(mid, hi) == 0) break;
        int sm = signOf(orbitValue(mid, steps));
        if (sm == 0) { hi = mid; }
        else if (sm == slo) { lo = mid; slo = sm; }
        else { hi = mid; }
    }
    return midpoint(lo, hi);
}

int main() {
    std::vector<Fixed> a;
    Fixed one; one.neg = false; one.m[7] = 1;
    a.push_back(one); // a1
    // a2: scan from 1 with step 0.01
    Fixed step2 = divideBy100();
    a.push_back(findRoot(4, one, step2));
    // n = 3..10
    for (int n = 3; n <= 10; ++n) {
        Fixed diff = subPos(a[n - 2], a[n - 3]); // a_{n-1} - a_{n-2}, positive
        Fixed step = shiftRightBits(diff, 5); // /32
        a.push_back(findRoot(1 << n, a[n - 2], step));
    }
    std::vector<long double> deltas(11, 0.0L);
    for (int n = 3; n <= 10; ++n) {
        Fixed dprev = subPos(a[n - 2], a[n - 3]);
        Fixed dcurr = subPos(a[n - 1], a[n - 2]);
        deltas[n] = magToLongDouble(dprev) / magToLongDouble(dcurr);
    }
    {
        std::ofstream out("steps.csv");
        out << "n,a,delta\n";
        for (int n = 1; n <= 10; ++n) {
            out << n << ',' << format30(a[n - 1]) << ',';
            if (n <= 2) out << "0\n";
            else {
                out << std::fixed << std::setprecision(15) << static_cast<double>(deltas[n]) << "\n";
            }
        }
    }
    // Extrapolate delta limit from last three deltas assuming geometric correction
    long double d8 = deltas[8], d9 = deltas[9], d10 = deltas[10];
    long double q = (d10 - d9) / (d9 - d8);
    long double deltaLimit = d10 + (d10 - d9) * q / (1.0L - q);
    long double dlast = fixedToLongDouble(subPos(a[9], a[8])); // a10-a9 as positive fixed diff
    // fixedToLongDouble of a positive diff works (mag)
    long double limitA = fixedToLongDouble(a[9]) + dlast / (deltaLimit - 1.0L);
    {
        std::ofstream out("results.json");
        out << "{\"delta\": " << std::fixed << std::setprecision(10) << static_cast<double>(deltaLimit)
            << ", \"limit\": " << std::fixed << std::setprecision(15) << static_cast<double>(limitA) << "}\n";
    }
    return 0;
}
