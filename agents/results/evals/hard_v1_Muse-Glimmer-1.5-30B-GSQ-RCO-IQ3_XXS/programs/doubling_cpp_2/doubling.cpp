#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

// Fixed-point decimal arithmetic: value = BigInt / 10^50.
// BigInt is signed, base 10^9, little-endian limbs.

struct BigInt {
    int sign = 0; // -1, 0, +1
    std::vector<std::uint32_t> d; // little endian, no leading zeros
};

static void normalize(BigInt &a) {
    while (!a.d.empty() && a.d.back() == 0) a.d.pop_back();
    if (a.d.empty()) a.sign = 0;
}

static BigInt addMag(const BigInt &a, const BigInt &b) {
    BigInt r;
    r.sign = 1;
    std::size_t n = a.d.size() > b.d.size() ? a.d.size() : b.d.size();
    r.d.assign(n, 0);
    std::uint64_t carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
        std::uint64_t v = carry;
        if (i < a.d.size()) v += a.d[i];
        if (i < b.d.size()) v += b.d[i];
        r.d[i] = static_cast<std::uint32_t>(v % 1000000000ULL);
        carry = v / 1000000000ULL;
    }
    if (carry) r.d.push_back(static_cast<std::uint32_t>(carry));
    normalize(r);
    return r;
}

// Requires |a| >= |b|.
static BigInt subMag(const BigInt &a, const BigInt &b) {
    BigInt r;
    r.sign = 1;
    r.d.assign(a.d.size(), 0);
    std::int64_t borrow = 0;
    for (std::size_t i = 0; i < a.d.size(); ++i) {
        std::int64_t v = static_cast<std::int64_t>(a.d[i]) - borrow;
        if (i < b.d.size()) v -= static_cast<std::int64_t>(b.d[i]);
        if (v < 0) {
            v += 1000000000LL;
            borrow = 1;
        } else {
            borrow = 0;
        }
        r.d[i] = static_cast<std::uint32_t>(v);
    }
    normalize(r);
    return r;
}

static int cmpMag(const BigInt &a, const BigInt &b) {
    if (a.d.size() != b.d.size()) return a.d.size() < b.d.size() ? -1 : 1;
    for (std::size_t i = a.d.size(); i-- > 0;) {
        if (a.d[i] != b.d[i]) return a.d[i] < b.d[i] ? -1 : 1;
    }
    return 0;
}

static BigInt addSigned(const BigInt &a, const BigInt &b) {
    if (a.sign == 0) return b;
    if (b.sign == 0) return a;
    if (a.sign == b.sign) {
        BigInt r = addMag(a, b);
        r.sign = a.sign;
        return r;
    }
    int c = cmpMag(a, b);
    if (c == 0) return BigInt();
    if (c > 0) {
        BigInt r = subMag(a, b);
        r.sign = a.sign;
        return r;
    }
    BigInt r = subMag(b, a);
    r.sign = b.sign;
    return r;
}

static BigInt subSigned(const BigInt &a, const BigInt &b) {
    BigInt nb = b;
    nb.sign = -nb.sign;
    return addSigned(a, nb);
}

static BigInt mulMag(const BigInt &a, const BigInt &b) {
    if (a.sign == 0 || b.sign == 0) return BigInt();
    BigInt r;
    r.sign = 1;
    r.d.assign(a.d.size() + b.d.size(), 0);
    for (std::size_t i = 0; i < a.d.size(); ++i) {
        std::uint64_t carry = 0;
        for (std::size_t j = 0; j < b.d.size(); ++j) {
            std::uint64_t v = static_cast<std::uint64_t>(a.d[i]) * b.d[j] + r.d[i + j] + carry;
            r.d[i + j] = static_cast<std::uint32_t>(v % 1000000000ULL);
            carry = v / 1000000000ULL;
        }
        std::size_t k = i + b.d.size();
        while (carry) {
            std::uint64_t v = static_cast<std::uint64_t>(r.d[k]) + carry;
            r.d[k] = static_cast<std::uint32_t>(v % 1000000000ULL);
            carry = v / 1000000000ULL;
            ++k;
        }
    }
    normalize(r);
    return r;
}

static BigInt mulSigned(const BigInt &a, const BigInt &b) {
    BigInt r = mulMag(a, b);
    if (r.sign != 0) r.sign = a.sign * b.sign;
    return r;
}

// Divide magnitude by a small integer, truncating.
static BigInt divSmallMag(const BigInt &a, std::uint32_t divisor) {
    BigInt r;
    r.sign = 1;
    r.d.assign(a.d.size(), 0);
    std::uint64_t rem = 0;
    for (std::size_t i = a.d.size(); i-- > 0;) {
        std::uint64_t cur = rem * 1000000000ULL + a.d[i];
        r.d[i] = static_cast<std::uint32_t>(cur / divisor);
        rem = cur % divisor;
    }
    normalize(r);
    return r;
}

static BigInt divSmallSigned(const BigInt &a, std::uint32_t divisor) {
    BigInt r = divSmallMag(a, divisor);
    if (r.sign != 0) r.sign = a.sign;
    return r;
}

// Divide by 10^50, truncating toward zero:
// first divide by 10^5, then drop 5 base-10^9 limbs.
static BigInt divPow10_50(const BigInt &a) {
    if (a.sign == 0) return BigInt();
    BigInt q = divSmallMag(a, 100000U);
    if (q.d.size() <= 5) return BigInt();
    q.d.erase(q.d.begin(), q.d.begin() + 5);
    q.sign = a.sign;
    normalize(q);
    return q;
}

static BigInt squareScaled(const BigInt &x) {
    return divPow10_50(mulSigned(x, x));
}

static BigInt oneScaled() {
    BigInt r;
    r.sign = 1;
    r.d.assign(6, 0);
    r.d[5] = 100000U; // 10^50 in base 10^9
    return r;
}

static BigInt makeFixedFromString(const std::string &s) {
    // Decimal string, e.g. "1", "0.001". Scaled by 10^50.
    std::string intpart, fracpart;
    std::size_t pos = s.find('.');
    if (pos == std::string::npos) {
        intpart = s;
    } else {
        intpart = s.substr(0, pos);
        fracpart = s.substr(pos + 1);
    }
    while (fracpart.size() < 50) fracpart.push_back('0');
    if (fracpart.size() > 50) fracpart = fracpart.substr(0, 50);
    std::string digits = intpart + fracpart;
    BigInt r;
    r.sign = 1;
    // Convert decimal string to base 10^9 limbs, from the right.
    for (std::size_t end = digits.size(); end > 0;) {
        std::size_t start = end > 9 ? end - 9 : 0;
        std::uint32_t limb = 0;
        for (std::size_t i = start; i < end; ++i) limb = limb * 10U + static_cast<std::uint32_t>(digits[i] - '0');
        r.d.push_back(limb);
        end = start;
    }
    normalize(r);
    return r;
}

// Decimal string of the scaled integer (without sign).
static std::string magDecimal(const BigInt &a) {
    if (a.sign == 0) return "0";
    std::string s = std::to_string(a.d.back());
    for (std::size_t i = a.d.size() - 1; i-- > 0;) {
        std::string chunk = std::to_string(a.d[i]);
        s += std::string(9 - chunk.size(), '0') + chunk;
    }
    return s;
}

// Value with exactly 30 fractional digits (truncated).
static std::string toFixed30(const BigInt &a) {
    std::string digits = magDecimal(a);
    if (digits.size() <= 50) digits = std::string(51 - digits.size(), '0') + digits;
    std::string intpart = digits.substr(0, digits.size() - 50);
    std::string frac = digits.substr(digits.size() - 50, 30);
    std::string out = (a.sign < 0 ? "-" : "") + intpart + "." + frac;
    return out;
}

static long double toLongDouble(const BigInt &a) {
    return std::strtold(toFixed30(a).c_str(), nullptr);
}

static int gSign(const BigInt &a, int steps) {
    BigInt x; // zero
    BigInt one = oneScaled();
    for (int i = 0; i < steps; ++i) {
        BigInt x2 = squareScaled(x);
        BigInt x4 = squareScaled(x2);
        BigInt prod = divPow10_50(mulSigned(a, x4));
        x = subSigned(one, prod);
    }
    return x.sign;
}

static BigInt bisectRoot(int steps, const BigInt &lo, const BigInt &hi, int loSign) {
    BigInt l = lo, h = hi;
    for (int iter = 0; iter < 90; ++iter) {
        BigInt mid = divSmallSigned(addSigned(l, h), 2U);
        if (mid.sign == 0 || cmpMag(mid, l) == 0 || cmpMag(mid, h) == 0) break;
        if (cmpMag(mid, l) == 0 && mid.sign == l.sign) break;
        // Compare mid with l/h as signed values: check equality by subtraction.
        if (subSigned(mid, l).sign == 0 || subSigned(mid, h).sign == 0) break;
        int ms = gSign(mid, steps);
        if (ms == 0) return mid;
        if (ms == loSign) l = mid;
        else h = mid;
    }
    BigInt mid = divSmallSigned(addSigned(l, h), 2U);
    return mid;
}

static BigInt findNextRoot(int steps, const BigInt &prev, const BigInt &h) {
    BigInt cur = addSigned(prev, h);
    int prevSign = gSign(cur, steps);
    if (prevSign == 0) return cur;
    for (int iter = 0; iter < 100000; ++iter) {
        BigInt next = addSigned(cur, h);
        int s = gSign(next, steps);
        if (s == 0) return next;
        if (s != prevSign) return bisectRoot(steps, cur, next, prevSign);
        cur = next;
        prevSign = s;
    }
    return cur; // unreachable in practice
}

int main() {
    const int MAXN = 13;
    std::vector<BigInt> a(MAXN + 1);
    a[1] = makeFixedFromString("1");

    for (int n = 2; n <= MAXN; ++n) {
        int steps = 1 << n;
        BigInt h;
        if (n == 2) {
            h = makeFixedFromString("0.001");
        } else {
            BigInt diff = subSigned(a[n - 1], a[n - 2]);
            h = divSmallSigned(diff, 2000U);
        }
        a[n] = findNextRoot(steps, a[n - 1], h);
    }

    std::vector<std::string> astr(11);
    for (int n = 1; n <= 10; ++n) astr[n] = toFixed30(a[n]);

    std::vector<long double> aval(11);
    for (int n = 1; n <= 10; ++n) aval[n] = std::strtold(astr[n].c_str(), nullptr);

    {
        std::ofstream out("steps.csv");
        out << "n,a,delta\n";
        out << std::fixed << std::setprecision(15);
        for (int n = 1; n <= 10; ++n) {
            long double delta = 0.0L;
            if (n >= 3) delta = (aval[n - 1] - aval[n - 2]) / (aval[n] - aval[n - 1]);
            out << n << "," << std::setprecision(30) << astr[n] << "," << std::setprecision(15) << (n >= 3 ? delta : 0.0L) << "\n";
            out << std::setprecision(15);
        }
    }

    // Extrapolate limits using a(11..13).
    std::vector<long double> all(MAXN + 1);
    for (int n = 1; n <= MAXN; ++n) all[n] = toLongDouble(a[n]);
    std::vector<long double> del(MAXN + 1, 0.0L);
    for (int n = 3; n <= MAXN; ++n) del[n] = (all[n - 1] - all[n - 2]) / (all[n] - all[n - 1]);

    long double r = (del[13] - del[12]) / (del[12] - del[11]);
    long double deltaLimit = del[13] + (del[13] - del[12]) * r / (1.0L - r);
    long double limit = all[13] + (all[13] - all[12]) / (deltaLimit - 1.0L);

    {
        std::ofstream out("results.json");
        out << std::fixed << std::setprecision(15);
        out << "{\"delta\": " << deltaLimit << ", \"limit\": " << limit << "}\n";
    }
    return 0;
}
