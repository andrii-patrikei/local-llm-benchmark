#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

const int SCALE = 512;

struct BigInt {
    bool neg = false;
    std::vector<std::uint64_t> d; // little endian, trimmed
};

void trim(BigInt &a) {
    while (!a.d.empty() && a.d.back() == 0) a.d.pop_back();
    if (a.d.empty()) a.neg = false;
}
BigInt makeZero() { return BigInt{}; }
BigInt fromUint64(std::uint64_t v) {
    BigInt r;
    if (v == 0) return r;
    r.d.push_back(v);
    return r;
}
int cmpMag(const BigInt &a, const BigInt &b) {
    if (a.d.size() != b.d.size()) return a.d.size() < b.d.size() ? -1 : 1;
    for (std::size_t i = a.d.size(); i-- > 0;) {
        if (a.d[i] != b.d[i]) return a.d[i] < b.d[i] ? -1 : 1;
    }
    return 0;
}
BigInt addMag(const BigInt &a, const BigInt &b) {
    BigInt r;
    std::size_t n = a.d.size() > b.d.size() ? a.d.size() : b.d.size();
    r.d.assign(n + 1, 0);
    __uint128_t carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
        __uint128_t av = i < a.d.size() ? a.d[i] : 0;
        __uint128_t bv = i < b.d.size() ? b.d[i] : 0;
        __uint128_t s = av + bv + carry;
        r.d[i] = (std::uint64_t)s;
        carry = s >> 64;
    }
    r.d[n] = (std::uint64_t)carry;
    trim(r);
    return r;
}
// requires |a| >= |b|
BigInt subMag(const BigInt &a, const BigInt &b) {
    BigInt r;
    r.d.assign(a.d.size(), 0);
    std::int64_t borrow = 0;
    for (std::size_t i = 0; i < a.d.size(); ++i) {
        __uint128_t av = a.d[i];
        __uint128_t bv = i < b.d.size() ? b.d[i] : 0;
        __uint128_t diff = av - bv - (std::uint64_t)borrow;
        // if underflow, diff wraps; detect
        if (av < bv + (std::uint64_t)borrow) {
            borrow = 1;
            r.d[i] = (std::uint64_t)(diff + ((__uint128_t)1 << 64));
        } else {
            borrow = 0;
            r.d[i] = (std::uint64_t)diff;
        }
    }
    trim(r);
    return r;
}
BigInt addSigned(const BigInt &a, const BigInt &b) {
    if (a.d.empty()) return b;
    if (b.d.empty()) return a;
    if (a.neg == b.neg) {
        BigInt r = addMag(a, b);
        r.neg = a.neg;
        trim(r);
        return r;
    }
    int c = cmpMag(a, b);
    if (c == 0) return makeZero();
    if (c > 0) {
        BigInt r = subMag(a, b);
        r.neg = a.neg;
        trim(r);
        return r;
    }
    BigInt r = subMag(b, a);
    r.neg = b.neg;
    trim(r);
    return r;
}
BigInt subSigned(const BigInt &a, const BigInt &b) {
    BigInt nb = b;
    if (!nb.d.empty()) nb.neg = !nb.neg;
    return addSigned(a, nb);
}
BigInt mulMag(const BigInt &a, const BigInt &b) {
    if (a.d.empty() || b.d.empty()) return makeZero();
    BigInt r;
    r.d.assign(a.d.size() + b.d.size(), 0);
    for (std::size_t i = 0; i < a.d.size(); ++i) {
        __uint128_t carry = 0;
        for (std::size_t j = 0; j < b.d.size(); ++j) {
            __uint128_t prod = (__uint128_t)a.d[i] * b.d[j] + r.d[i + j] + carry;
            r.d[i + j] = (std::uint64_t)prod;
            carry = prod >> 64;
        }
        r.d[i + b.d.size()] = (std::uint64_t)carry;
    }
    trim(r);
    return r;
}
BigInt mulSigned(const BigInt &a, const BigInt &b) {
    BigInt r = mulMag(a, b);
    if (!r.d.empty()) r.neg = (a.neg != b.neg);
    return r;
}
BigInt shiftRightMag(const BigInt &a, int bits) {
    if (a.d.empty()) return makeZero();
    int words = bits / 64;
    int rem = bits % 64;
    if ((int)a.d.size() <= words) return makeZero();
    BigInt r;
    r.d.assign(a.d.size() - words, 0);
    for (std::size_t i = 0; i < r.d.size(); ++i) {
        std::uint64_t lo = a.d[i + words] >> rem;
        if (rem && i + words + 1 < a.d.size()) {
            lo |= a.d[i + words + 1] << (64 - rem);
        }
        r.d[i] = lo;
    }
    trim(r);
    return r;
}
BigInt shiftRightSigned(const BigInt &a, int bits) {
    BigInt r = shiftRightMag(a, bits);
    if (!r.d.empty()) r.neg = a.neg;
    return r;
}
BigInt shiftLeftMag(const BigInt &a, int bits) {
    if (a.d.empty()) return makeZero();
    int words = bits / 64;
    int rem = bits % 64;
    BigInt r;
    r.d.assign(words, 0);
    for (std::size_t i = 0; i < a.d.size(); ++i) {
        std::uint64_t lo = a.d[i] << rem;
        r.d.push_back(lo);
        if (rem && i + 1 < a.d.size()) {
            // carry will be handled by next iteration's lo? No: need OR
            // Actually next iteration sets lo from its own shift; carry must be added.
            // We handle by adding carry to next element after loop? Simpler: do below.
        }
    }
    // redo correctly:
    r.d.assign(a.d.size() + words + 1, 0);
    for (std::size_t i = 0; i < a.d.size(); ++i) {
        r.d[i + words] |= a.d[i] << rem;
        if (rem) r.d[i + words + 1] |= a.d[i] >> (64 - rem);
    }
    trim(r);
    return r;
}
BigInt divSmallMag(const BigInt &a, std::uint64_t div, std::uint64_t *remOut) {
    BigInt r;
    r.d.assign(a.d.size(), 0);
    __uint128_t rem = 0;
    for (std::size_t i = a.d.size(); i-- > 0;) {
        __uint128_t cur = (rem << 64) | a.d[i];
        r.d[i] = (std::uint64_t)(cur / div);
        rem = cur % div;
    }
    if (remOut) *remOut = (std::uint64_t)rem;
    trim(r);
    return r;
}
BigInt mulSmallMag(const BigInt &a, std::uint64_t m) {
    if (a.d.empty() || m == 0) return makeZero();
    BigInt r;
    r.d.assign(a.d.size() + 1, 0);
    __uint128_t carry = 0;
    for (std::size_t i = 0; i < a.d.size(); ++i) {
        __uint128_t prod = (__uint128_t)a.d[i] * m + carry;
        r.d[i] = (std::uint64_t)prod;
        carry = prod >> 64;
    }
    r.d[a.d.size()] = (std::uint64_t)carry;
    trim(r);
    return r;
}
BigInt lowBitsMag(const BigInt &a, int bits) {
    int words = bits / 64;
    int rem = bits % 64;
    BigInt r;
    if ((int)a.d.size() <= words) return a;
    r.d.assign(words + (rem ? 1 : 0), 0);
    for (std::size_t i = 0; i < r.d.size() && i < a.d.size(); ++i) {
        std::uint64_t v = a.d[i];
        if (rem && i == (std::size_t)words) {
            v &= ((std::uint64_t)1 << rem) - 1ULL;
            if (rem == 0) v = 0;
        }
        r.d[i] = v;
    }
    trim(r);
    return r;
}

BigInt oneFixed() {
    BigInt r = shiftLeftMag(fromUint64(1), SCALE);
    return r;
}
BigInt mulFixed(const BigInt &a, const BigInt &b) {
    return shiftRightSigned(mulSigned(a, b), SCALE);
}
BigInt divSmallSigned(const BigInt &a, std::uint64_t div) {
    BigInt r = divSmallMag(a, div, nullptr);
    if (!r.d.empty()) r.neg = a.neg;
    return r;
}
int signOf(const BigInt &a) {
    if (a.d.empty()) return 0;
    return a.neg ? -1 : 1;
}
int evalSign(const BigInt &a, int m) {
    BigInt x = makeZero();
    BigInt one = oneFixed();
    for (int k = 0; k < m; ++k) {
        BigInt x2 = mulFixed(x, x);
        BigInt x4 = mulFixed(x2, x2);
        BigInt term = mulFixed(a, x4);
        x = subSigned(one, term);
    }
    return signOf(x);
}
long double toLongDouble(const BigInt &a) {
    if (a.d.empty()) return 0.0L;
    BigInt shifted = shiftRightMag(a, SCALE - 64);
    __uint128_t val = 0;
    if (!shifted.d.empty()) val |= (__uint128_t)shifted.d[0];
    if (shifted.d.size() > 1) val |= (__uint128_t)shifted.d[1] << 64;
    long double v = (long double)val;
    v = std::ldexpl(v, -64);
    return a.neg ? -v : v;
}
std::string decimal30(const BigInt &a) {
    // a assumed >= 0
    BigInt intpart = shiftRightMag(a, SCALE);
    // integer to string
    std::string intstr;
    BigInt cur = intpart;
    if (cur.d.empty()) intstr = "0";
    while (!cur.d.empty()) {
        std::uint64_t rem = 0;
        cur = divSmallMag(cur, 10, &rem);
        intstr.push_back((char)('0' + (int)rem));
    }
    std::reverse(intstr.begin(), intstr.end());
    BigInt rem = lowBitsMag(a, SCALE);
    std::string frac;
    for (int i = 0; i < 31; ++i) {
        rem = mulSmallMag(rem, 10);
        BigInt digitBig = shiftRightMag(rem, SCALE);
        int digit = 0;
        if (!digitBig.d.empty()) digit = (int)digitBig.d[0];
        frac.push_back((char)('0' + digit));
        rem = lowBitsMag(rem, SCALE);
    }
    if (frac[30] >= '5') {
        int i = 29;
        while (i >= 0 && frac[i] == '9') { frac[i] = '0'; --i; }
        if (i >= 0) frac[i] = (char)(frac[i] + 1);
        else {
            // carry into integer part
            int j = (int)intstr.size() - 1;
            while (j >= 0 && intstr[j] == '9') { intstr[j] = '0'; --j; }
            if (j >= 0) intstr[j] = (char)(intstr[j] + 1);
            else intstr = "1" + intstr;
        }
    }
    frac.resize(30);
    return intstr + "." + frac;
}
BigInt findRoot(int m, const BigInt &prev, const BigInt &step) {
    BigInt lo = addSigned(prev, step);
    int flo = evalSign(lo, m);
    BigInt hi = addSigned(lo, step);
    int fhi = evalSign(hi, m);
    // scan until sign change
    while (flo == 0 || fhi == 0 || flo == fhi) {
        if (fhi == 0) {
            // hi is a root; accept as bracket with lo below (should not happen)
            return hi;
        }
        lo = hi;
        flo = fhi;
        hi = addSigned(hi, step);
        fhi = evalSign(hi, m);
        if (fhi == 0) return hi;
    }
    for (int iter = 0; iter < 110; ++iter) {
        BigInt mid = shiftRightSigned(addSigned(lo, hi), 1);
        int fm = evalSign(mid, m);
        if (fm == 0) return mid;
        if (fm == flo) {
            lo = mid;
            flo = fm;
        } else {
            hi = mid;
        }
    }
    return shiftRightSigned(addSigned(lo, hi), 1);
}

int main() {
    std::vector<BigInt> avals(11);
    avals[1] = oneFixed();
    // a2: scan from 1 with step 0.01
    {
        BigInt step = divSmallSigned(oneFixed(), 100); // 0.01
        avals[2] = findRoot(4, avals[1], step);
    }
    for (int n = 3; n <= 10; ++n) {
        BigInt gap = subSigned(avals[n - 1], avals[n - 2]);
        BigInt step = divSmallSigned(gap, 58);
        avals[n] = findRoot(1 << n, avals[n - 1], step);
    }
    std::vector<long double> al(11);
    for (int i = 1; i <= 10; ++i) al[i] = toLongDouble(avals[i]);
    std::vector<long double> deltas(11, 0.0L);
    for (int n = 3; n <= 10; ++n) {
        deltas[n] = (al[n - 1] - al[n - 2]) / (al[n] - al[n - 1]);
    }
    long double q = (deltas[10] - deltas[9]) / (deltas[9] - deltas[8]);
    long double deltaLimit = deltas[10] - (deltas[10] - deltas[9]) * q / (q - 1.0L);
    long double limit = al[10] + (al[10] - al[9]) / (deltaLimit - 1.0L);
    {
        std::ofstream out("steps.csv");
        out << "n,a,delta\n";
        out << std::fixed << std::setprecision(30);
        for (int n = 1; n <= 10; ++n) {
            out << n << ',' << decimal30(avals[n]) << ',';
            if (n <= 2) out << "0\n";
            else {
                out << std::fixed << std::setprecision(15) << (double)deltas[n] << "\n";
                out << std::fixed << std::setprecision(30);
            }
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"delta\": " << std::fixed << std::setprecision(10) << (double)deltaLimit
            << ", \"limit\": " << std::fixed << std::setprecision(15) << (double)limit << "}\n";
    }
    return 0;
}
