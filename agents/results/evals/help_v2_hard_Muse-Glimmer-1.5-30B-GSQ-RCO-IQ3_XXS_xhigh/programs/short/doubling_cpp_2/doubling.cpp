#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

namespace {

// Fixed-point numbers with 256 fractional bits: value = sign * mag / 2^256.
// mag is little-endian, base 2^32, 9 limbs (enough for |value| <= 2).

struct Fixed {
    int sign = 0; // -1, 0, 1
    std::array<uint32_t, 9> mag{};
};

Fixed zeroFixed() {
    Fixed f;
    f.sign = 0;
    f.mag.fill(0);
    return f;
}

Fixed oneFixed() {
    Fixed f;
    f.sign = 1;
    f.mag.fill(0);
    f.mag[8] = 1; // 2^256 / 2^256 = 1
    return f;
}

bool isZeroMag(const std::array<uint32_t, 9> &m) {
    for (uint32_t v : m) {
        if (v != 0) return false;
    }
    return true;
}

int compareMag(const std::array<uint32_t, 9> &a, const std::array<uint32_t, 9> &b) {
    for (int i = 8; i >= 0; --i) {
        if (a[i] != b[i]) return a[i] > b[i] ? 1 : -1;
    }
    return 0;
}

std::array<uint32_t, 9> addMag(const std::array<uint32_t, 9> &a,
                               const std::array<uint32_t, 9> &b) {
    std::array<uint32_t, 9> r{};
    uint64_t carry = 0;
    for (int i = 0; i < 9; ++i) {
        uint64_t cur = (uint64_t)a[i] + (uint64_t)b[i] + carry;
        r[i] = (uint32_t)(cur & 0xffffffffULL);
        carry = cur >> 32;
    }
    return r;
}

std::array<uint32_t, 9> subMag(const std::array<uint32_t, 9> &a,
                               const std::array<uint32_t, 9> &b) {
    // requires a >= b
    std::array<uint32_t, 9> r{};
    int64_t borrow = 0;
    for (int i = 0; i < 9; ++i) {
        int64_t cur = (int64_t)a[i] - (int64_t)b[i] - borrow;
        if (cur < 0) {
            cur += (int64_t)1 << 32;
            borrow = 1;
        } else {
            borrow = 0;
        }
        r[i] = (uint32_t)cur;
    }
    return r;
}

Fixed addFixed(const Fixed &a, const Fixed &b) {
    if (a.sign == 0) return b;
    if (b.sign == 0) return a;
    if (a.sign == b.sign) {
        Fixed r;
        r.mag = addMag(a.mag, b.mag);
        r.sign = isZeroMag(r.mag) ? 0 : a.sign;
        return r;
    }
    int cmp = compareMag(a.mag, b.mag);
    if (cmp == 0) return zeroFixed();
    Fixed r;
    if (cmp > 0) {
        r.mag = subMag(a.mag, b.mag);
        r.sign = a.sign;
    } else {
        r.mag = subMag(b.mag, a.mag);
        r.sign = b.sign;
    }
    if (isZeroMag(r.mag)) r.sign = 0;
    return r;
}

Fixed subFixed(const Fixed &a, const Fixed &b) {
    Fixed nb = b;
    nb.sign = -nb.sign;
    return addFixed(a, nb);
}

Fixed mulFixed(const Fixed &a, const Fixed &b) {
    if (a.sign == 0 || b.sign == 0) return zeroFixed();
    std::array<uint32_t, 18> prod{};
    prod.fill(0);
    for (int i = 0; i < 9; ++i) {
        uint64_t carry = 0;
        for (int j = 0; j < 9; ++j) {
            uint64_t cur = (uint64_t)a.mag[i] * (uint64_t)b.mag[j] + (uint64_t)prod[i + j] + carry;
            prod[i + j] = (uint32_t)(cur & 0xffffffffULL);
            carry = cur >> 32;
        }
        int k = i + 9;
        while (carry != 0 && k < 18) {
            uint64_t cur = (uint64_t)prod[k] + carry;
            prod[k] = (uint32_t)(cur & 0xffffffffULL);
            carry = cur >> 32;
            ++k;
        }
    }
    // Desired mag = prod / 2^256: drop 8 limbs.
    std::array<uint32_t, 9> r{};
    for (int i = 0; i < 9; ++i) {
        r[i] = prod[i + 8];
    }
    // Round to nearest: remainder >= 2^255 iff limb 7 >= 0x80000000.
    bool roundUp = (prod[7] >= 0x80000000u);
    if (roundUp) {
        uint64_t carry = 1;
        for (int i = 0; i < 9 && carry != 0; ++i) {
            uint64_t cur = (uint64_t)r[i] + carry;
            r[i] = (uint32_t)(cur & 0xffffffffULL);
            carry = cur >> 32;
        }
    }
    Fixed res;
    res.mag = r;
    res.sign = isZeroMag(r) ? 0 : (a.sign * b.sign);
    return res;
}

// Divide by a small unsigned integer, rounding to nearest.
Fixed divByUInt(const Fixed &a, uint32_t d) {
    if (a.sign == 0) return zeroFixed();
    std::array<uint32_t, 9> q{};
    q.fill(0);
    uint64_t rem = 0;
    for (int i = 8; i >= 0; --i) {
        uint64_t cur = (rem << 32) | (uint64_t)a.mag[i];
        q[i] = (uint32_t)(cur / (uint64_t)d);
        rem = cur % (uint64_t)d;
    }
    if (2 * rem >= (uint64_t)d) {
        uint64_t carry = 1;
        for (int i = 0; i < 9 && carry != 0; ++i) {
            uint64_t cur = (uint64_t)q[i] + carry;
            q[i] = (uint32_t)(cur & 0xffffffffULL);
            carry = cur >> 32;
        }
    }
    Fixed r;
    r.mag = q;
    r.sign = isZeroMag(q) ? 0 : a.sign;
    return r;
}

bool fixedEqual(const Fixed &a, const Fixed &b) {
    return a.sign == b.sign && a.mag == b.mag;
}

long double toLongDouble(const Fixed &f) {
    if (f.sign == 0) return 0.0L;
    long double v = 0.0L;
    for (int i = 8; i >= 0; --i) {
        v = v * 4294967296.0L + (long double)f.mag[i];
    }
    for (int i = 0; i < 8; ++i) {
        v /= 4294967296.0L;
    }
    return f.sign > 0 ? v : -v;
}

// Convert to a decimal string with exactly 30 digits after the point.
std::string fixedToDecimal30(const Fixed &f) {
    if (f.sign == 0) {
        return "0." + std::string(30, '0');
    }
    // M = mag * 10^30, by repeated multiplication by 10.
    std::vector<uint32_t> m(f.mag.begin(), f.mag.end());
    while (!m.empty() && m.back() == 0) m.pop_back();
    for (int iter = 0; iter < 30; ++iter) {
        uint64_t carry = 0;
        for (size_t i = 0; i < m.size(); ++i) {
            uint64_t cur = (uint64_t)m[i] * 10ULL + carry;
            m[i] = (uint32_t)(cur & 0xffffffffULL);
            carry = cur >> 32;
        }
        if (carry != 0) m.push_back((uint32_t)carry);
    }
    // Q = M / 2^256: drop 8 limbs, round if limb 7 >= 0x80000000.
    bool roundUp = (m.size() > 7 && m[7] >= 0x80000000u);
    std::vector<uint32_t> q;
    if (m.size() > 8) {
        q.assign(m.begin() + 8, m.end());
    }
    if (roundUp) {
        uint64_t carry = 1;
        for (size_t i = 0; i < q.size() && carry != 0; ++i) {
            uint64_t cur = (uint64_t)q[i] + carry;
            q[i] = (uint32_t)(cur & 0xffffffffULL);
            carry = cur >> 32;
        }
        if (carry != 0) q.push_back((uint32_t)carry);
    }
    while (!q.empty() && q.back() == 0) q.pop_back();
    // Decimal digits of q by repeated division by 10.
    std::string digits;
    std::vector<uint32_t> work = q;
    if (work.empty()) {
        digits = "0";
    } else {
        while (!work.empty()) {
            uint64_t rem = 0;
            for (int i = (int)work.size() - 1; i >= 0; --i) {
                uint64_t cur = (rem << 32) | (uint64_t)work[i];
                work[i] = (uint32_t)(cur / 10ULL);
                rem = cur % 10ULL;
            }
            digits.push_back((char)('0' + (int)rem));
            while (!work.empty() && work.back() == 0) work.pop_back();
        }
        for (size_t i = 0, j = digits.size() - 1; i < j; ++i, --j) {
            std::swap(digits[i], digits[j]);
        }
    }
    if (digits.size() < 31) {
        digits = std::string(31 - digits.size(), '0') + digits;
    }
    size_t intDigits = digits.size() - 30;
    std::string out;
    if (f.sign < 0) out.push_back('-');
    out += digits.substr(0, intDigits);
    out.push_back('.');
    out += digits.substr(intDigits);
    return out;
}

Fixed evalF(const Fixed &a, int n) {
    Fixed one = oneFixed();
    Fixed x = zeroFixed();
    int steps = 1 << n;
    for (int i = 0; i < steps; ++i) {
        Fixed x2 = mulFixed(x, x);
        Fixed x4 = mulFixed(x2, x2);
        Fixed ax4 = mulFixed(a, x4);
        x = subFixed(one, ax4);
    }
    return x;
}

Fixed bisectRoot(int n, Fixed lo, Fixed hi, int signLo) {
    for (int iter = 0; iter < 130; ++iter) {
        Fixed mid = divByUInt(addFixed(lo, hi), 2u);
        if (fixedEqual(mid, lo) || fixedEqual(mid, hi)) break;
        Fixed fm = evalF(mid, n);
        if (fm.sign == 0) {
            lo = mid;
            hi = mid;
            break;
        }
        if (fm.sign == signLo) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return divByUInt(addFixed(lo, hi), 2u);
}

} // namespace

int main() {
    std::vector<Fixed> avals;
    avals.push_back(oneFixed()); // a(1) = 1

    for (int n = 2; n <= 10; ++n) {
        Fixed prev = avals.back();
        Fixed step;
        if (n <= 3) {
            step = divByUInt(oneFixed(), 1000u); // 0.001
        } else {
            Fixed prevGap = subFixed(avals[avals.size() - 1], avals[avals.size() - 2]);
            long double d1 = toLongDouble(subFixed(avals[avals.size() - 2], avals[avals.size() - 3]));
            long double d2 = toLongDouble(prevGap);
            long double deltaPrev = d1 / d2;
            uint32_t denom = (uint32_t)std::ceil(20.0L * deltaPrev);
            if (denom == 0) denom = 1;
            step = divByUInt(prevGap, denom);
        }
        Fixed prevA = addFixed(prev, step);
        Fixed prevF = evalF(prevA, n);
        Fixed lo;
        Fixed hi;
        bool found = false;
        if (prevF.sign == 0) {
            lo = prevA;
            hi = prevA;
            found = true;
        } else {
            for (int iter = 0; iter < 1000; ++iter) {
                Fixed nextA = addFixed(prevA, step);
                Fixed fNext = evalF(nextA, n);
                if (fNext.sign == 0) {
                    lo = nextA;
                    hi = nextA;
                    found = true;
                    break;
                }
                if (fNext.sign != 0 && prevF.sign != 0 && fNext.sign != prevF.sign) {
                    lo = prevA;
                    hi = nextA;
                    found = true;
                    break;
                }
                prevA = nextA;
                prevF = fNext;
            }
        }
        if (!found) {
            return 1;
        }
        Fixed root;
        if (fixedEqual(lo, hi)) {
            root = lo;
        } else {
            root = bisectRoot(n, lo, hi, evalF(lo, n).sign);
        }
        avals.push_back(root);
    }

    // deltas as long double, from exact fixed-point differences.
    std::vector<long double> deltas(11, 0.0L);
    for (int n = 3; n <= 10; ++n) {
        long double num = toLongDouble(subFixed(avals[n - 2], avals[n - 3]));
        long double den = toLongDouble(subFixed(avals[n - 1], avals[n - 2]));
        deltas[n] = num / den;
    }

    {
        std::ofstream out("steps.csv");
        out << "n,a,delta\n";
        for (int n = 1; n <= 10; ++n) {
            out << n << ',' << fixedToDecimal30(avals[n - 1]) << ',';
            if (n <= 2) {
                out << "0\n";
            } else {
                std::ostringstream oss;
                oss << std::fixed << std::setprecision(15) << deltas[n];
                out << oss.str() << '\n';
            }
        }
    }

    // Extrapolate the limit of a(n) and of delta(n).
    long double d10 = deltas[10];
    long double d9 = deltas[9];
    long double d8 = deltas[8];
    long double r = (d10 - d9) / (d9 - d8);
    long double deltaLimit = d10;
    long double limitVal = toLongDouble(avals[9]) +
        toLongDouble(subFixed(avals[9], avals[8])) / (d10 - 1.0L);
    if (std::fabs(r) < 0.9L && r != 1.0L) {
        deltaLimit = d10 - (d10 - d9) * r / (r - 1.0L);
        long double g10 = toLongDouble(subFixed(avals[9], avals[8]));
        long double term = g10;
        long double sum = 0.0L;
        long double rk = 1.0L;
        for (int k = 1; k <= 100; ++k) {
            rk *= r; // r^k
            long double dk = deltaLimit + (d10 - deltaLimit) * rk;
            term /= dk;
            sum += term;
            if (std::fabs(term) < 1e-25L) break;
        }
        limitVal = toLongDouble(avals[9]) + sum;
    }
    {
        std::ofstream out("results.json");
        std::ostringstream dstr;
        dstr << std::fixed << std::setprecision(12) << deltaLimit;
        std::ostringstream lstr;
        lstr << std::fixed << std::setprecision(15) << limitVal;
        out << "{\"delta\": " << dstr.str() << ", \"limit\": " << lstr.str() << "}\n";
    }
    return 0;
}
