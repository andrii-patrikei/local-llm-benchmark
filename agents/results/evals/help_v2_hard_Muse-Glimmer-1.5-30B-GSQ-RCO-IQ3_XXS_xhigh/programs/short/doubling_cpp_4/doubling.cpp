#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <utility>

struct BigInt {
    int sign = 0; // -1, 0, 1
    std::uint64_t m[5] = {0, 0, 0, 0, 0};
};

static bool isZero(const BigInt &a) {
    for (int i = 0; i < 5; ++i) {
        if (a.m[i] != 0) return false;
    }
    return true;
}

static int cmpMag(const BigInt &a, const BigInt &b) {
    for (int i = 4; i >= 0; --i) {
        if (a.m[i] != b.m[i]) return a.m[i] > b.m[i] ? 1 : -1;
    }
    return 0;
}

static int cmpSigned(const BigInt &a, const BigInt &b) {
    if (a.sign != b.sign) return a.sign > b.sign ? 1 : -1;
    if (a.sign == 0) return 0;
    return cmpMag(a, b);
}

static bool equalBig(const BigInt &a, const BigInt &b) {
    return a.sign == b.sign && cmpMag(a, b) == 0;
}

static BigInt addMag(const BigInt &a, const BigInt &b) {
    BigInt out;
    out.sign = 1;
    __int128 carry = 0;
    for (int i = 0; i < 5; ++i) {
        __int128 cur = (__int128)a.m[i] + (__int128)b.m[i] + carry;
        out.m[i] = (std::uint64_t)cur;
        carry = cur >> 64;
    }
    if (isZero(out)) out.sign = 0;
    return out;
}

static BigInt subMag(const BigInt &a, const BigInt &b) {
    // assumes |a| >= |b|
    BigInt out;
    out.sign = 1;
    __int128 borrow = 0;
    for (int i = 0; i < 5; ++i) {
        __int128 cur = (__int128)a.m[i] - (__int128)b.m[i] - borrow;
        if (cur < 0) {
            cur += (__int128)1 << 64;
            borrow = 1;
        } else {
            borrow = 0;
        }
        out.m[i] = (std::uint64_t)cur;
    }
    if (isZero(out)) out.sign = 0;
    return out;
}

static BigInt addSigned(const BigInt &a, const BigInt &b) {
    if (a.sign == 0) return b;
    if (b.sign == 0) return a;
    if (a.sign == b.sign) {
        BigInt out = addMag(a, b);
        out.sign = a.sign;
        if (isZero(out)) out.sign = 0;
        return out;
    }
    int c = cmpMag(a, b);
    if (c == 0) {
        BigInt out;
        out.sign = 0;
        return out;
    }
    if (c > 0) {
        BigInt out = subMag(a, b);
        out.sign = a.sign;
        if (isZero(out)) out.sign = 0;
        return out;
    }
    BigInt out = subMag(b, a);
    out.sign = b.sign;
    if (isZero(out)) out.sign = 0;
    return out;
}

static BigInt negBig(const BigInt &a) {
    BigInt out = a;
    out.sign = -a.sign;
    return out;
}

static BigInt subSigned(const BigInt &a, const BigInt &b) {
    return addSigned(a, negBig(b));
}

static BigInt mulFixed(const BigInt &a, const BigInt &b) {
    if (a.sign == 0 || b.sign == 0) {
        BigInt out;
        out.sign = 0;
        return out;
    }
    std::uint64_t res[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < 5; ++i) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < 5; ++j) {
            unsigned __int128 cur =
                (unsigned __int128)res[i + j] + carry +
                (unsigned __int128)a.m[i] * (unsigned __int128)b.m[j];
            res[i + j] = (std::uint64_t)cur;
            carry = cur >> 64;
        }
        res[i + 5] = (std::uint64_t)carry;
    }
    BigInt out;
    out.sign = a.sign * b.sign;
    for (int k = 0; k < 5; ++k) {
        out.m[k] = res[k + 4];
    }
    if (isZero(out)) out.sign = 0;
    return out;
}

static BigInt mulSmall(const BigInt &a, std::uint64_t d) {
    if (a.sign == 0 || d == 0) {
        BigInt out;
        out.sign = 0;
        return out;
    }
    BigInt out;
    out.sign = a.sign;
    __int128 carry = 0;
    for (int i = 0; i < 5; ++i) {
        __int128 cur = (__int128)a.m[i] * (__int128)d + carry;
        out.m[i] = (std::uint64_t)cur;
        carry = cur >> 64;
    }
    if (isZero(out)) out.sign = 0;
    return out;
}

struct DivSmallResult {
    BigInt q;
    std::uint64_t r = 0;
};

static DivSmallResult divSmall(const BigInt &a, std::uint64_t d) {
    DivSmallResult out;
    out.q.sign = a.sign;
    __int128 rem = 0;
    for (int i = 4; i >= 0; --i) {
        __int128 cur = (rem << 64) | (__int128)a.m[i];
        out.q.m[i] = (std::uint64_t)(cur / (__int128)d);
        rem = cur % (__int128)d;
    }
    out.r = (std::uint64_t)rem;
    if (isZero(out.q)) out.q.sign = 0;
    return out;
}

static BigInt shiftRight1(const BigInt &a) {
    if (a.sign == 0) return a;
    BigInt out;
    out.sign = a.sign;
    for (int i = 0; i < 4; ++i) {
        out.m[i] = (a.m[i] >> 1) | (a.m[i + 1] << 63);
    }
    out.m[4] = a.m[4] >> 1;
    if (isZero(out)) out.sign = 0;
    return out;
}

static BigInt makeZero() {
    BigInt out;
    out.sign = 0;
    return out;
}

static BigInt makeOne() {
    BigInt out;
    out.sign = 1;
    out.m[4] = 1;
    return out;
}

static BigInt makeHalf() {
    BigInt out;
    out.sign = 1;
    out.m[3] = std::uint64_t(1) << 63;
    return out;
}

static BigInt evalF(const BigInt &a, int steps) {
    BigInt x = makeZero();
    BigInt one = makeOne();
    for (int i = 0; i < steps; ++i) {
        BigInt x2 = mulFixed(x, x);
        BigInt x4 = mulFixed(x2, x2);
        BigInt prod = mulFixed(a, x4);
        x = subSigned(one, prod);
    }
    return x;
}

static std::string decimalString(const BigInt &a, int digits) {
    std::uint64_t ip = a.m[4];
    BigInt rem;
    rem.sign = 1;
    for (int i = 0; i < 4; ++i) rem.m[i] = a.m[i];
    rem.m[4] = 0;
    std::string out = std::to_string(ip) + '.';
    for (int i = 0; i < digits; ++i) {
        rem = mulSmall(rem, 10);
        int digit = (int)rem.m[4];
        out.push_back(static_cast<char>('0' + digit));
        rem.m[4] = 0;
    }
    return out;
}

// Decimal digit vectors, least significant first.
static void normalizeDec(std::vector<int> &a) {
    while (a.size() > 1 && a.back() == 0) a.pop_back();
}

static int cmpDec(const std::vector<int> &a, const std::vector<int> &b) {
    std::vector<int> aa = a;
    std::vector<int> bb = b;
    normalizeDec(aa);
    normalizeDec(bb);
    if (aa.size() != bb.size()) return aa.size() > bb.size() ? 1 : -1;
    for (int i = static_cast<int>(aa.size()) - 1; i >= 0; --i) {
        if (aa[i] != bb[i]) return aa[i] > bb[i] ? 1 : -1;
    }
    return 0;
}

static std::vector<int> mulSmallDec(const std::vector<int> &a, int d) {
    if (d == 0) return std::vector<int>{0};
    std::vector<int> out;
    int carry = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        int cur = a[i] * d + carry;
        out.push_back(cur % 10);
        carry = cur / 10;
    }
    while (carry > 0) {
        out.push_back(carry % 10);
        carry /= 10;
    }
    normalizeDec(out);
    return out;
}

static std::vector<int> subDec(const std::vector<int> &a,
                               const std::vector<int> &b) {
    std::vector<int> out;
    int borrow = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        int bv = i < b.size() ? b[i] : 0;
        int cur = a[i] - borrow - bv;
        if (cur < 0) {
            cur += 10;
            borrow = 1;
        } else {
            borrow = 0;
        }
        out.push_back(cur);
    }
    normalizeDec(out);
    return out;
}

static std::vector<int> binaryToDecimal(const BigInt &a) {
    if (isZero(a)) return std::vector<int>{0};
    std::vector<int> digits;
    BigInt cur = a;
    cur.sign = 1;
    while (!isZero(cur)) {
        DivSmallResult r = divSmall(cur, 10);
        digits.push_back(static_cast<int>(r.r));
        cur = r.q;
    }
    normalizeDec(digits);
    return digits;
}

static std::string ratioDecimal(const BigInt &num, const BigInt &den,
                               int fracDigits) {
    std::vector<int> ndec = binaryToDecimal(num);
    std::vector<int> ddec = binaryToDecimal(den);
    std::vector<int> rem{0};
    std::vector<int> qint; // most significant first
    for (int idx = static_cast<int>(ndec.size()) - 1; idx >= 0; --idx) {
        rem = mulSmallDec(rem, 10);
        // add digit ndec[idx]
        rem[0] += ndec[idx];
        int carry = rem[0] / 10;
        rem[0] %= 10;
        std::size_t pos = 1;
        while (carry > 0) {
            if (pos >= rem.size()) rem.push_back(0);
            rem[pos] += carry;
            carry = rem[pos] / 10;
            rem[pos] %= 10;
            ++pos;
        }
        normalizeDec(rem);
        int qdigit = 0;
        std::vector<int> prod{0};
        for (int trial = 9; trial >= 0; --trial) {
            std::vector<int> p = mulSmallDec(ddec, trial);
            if (cmpDec(p, rem) <= 0) {
                qdigit = trial;
                prod = p;
                break;
            }
        }
        qint.push_back(qdigit);
        if (qdigit != 0) {
            rem = subDec(rem, prod);
        }
    }
    // strip leading zeros
    std::size_t start = 0;
    while (start + 1 < qint.size() && qint[start] == 0) ++start;
    std::string out;
    for (std::size_t i = start; i < qint.size(); ++i) {
        out.push_back(static_cast<char>('0' + qint[i]));
    }
    out.push_back('.');
    for (int i = 0; i < fracDigits; ++i) {
        rem = mulSmallDec(rem, 10);
        int qdigit = 0;
        std::vector<int> prod{0};
        for (int trial = 9; trial >= 0; --trial) {
            std::vector<int> p = mulSmallDec(ddec, trial);
            if (cmpDec(p, rem) <= 0) {
                qdigit = trial;
                prod = p;
                break;
            }
        }
        out.push_back(static_cast<char>('0' + qdigit));
        if (qdigit != 0) {
            rem = subDec(rem, prod);
        }
    }
    return out;
}

static BigInt bisectRoot(BigInt lo, BigInt hi, BigInt vlo, int steps) {
    while (true) {
        BigInt diff = subSigned(hi, lo);
        if (diff.sign == 0) break;
        bool oneUnit = (diff.m[0] == 1 && diff.m[1] == 0 && diff.m[2] == 0 &&
                        diff.m[3] == 0 && diff.m[4] == 0);
        if (oneUnit) break;
        BigInt mid = shiftRight1(addSigned(lo, hi));
        if (equalBig(mid, lo) || equalBig(mid, hi)) break;
        BigInt vm = evalF(mid, steps);
        if (vm.sign == 0) return mid;
        if (vm.sign == vlo.sign) {
            lo = mid;
            vlo = vm;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static BigInt findNext(const BigInt &aPrev, int n, const BigInt &pred) {
    int steps = 1 << n;
    BigInt h = divSmall(pred, 100).q;
    BigInt lo = addSigned(aPrev, divSmall(pred, 1000).q);
    BigInt vlo = evalF(lo, steps);
    BigInt cur = lo;
    BigInt limit = addSigned(aPrev, mulSmall(pred, 10));
    int guard = 0;
    while (true) {
        BigInt next = addSigned(cur, h);
        if (cmpSigned(next, limit) > 0) {
            // Should not happen with the predicted step size.
            // Continue a little further rather than fail.
            if (guard > 2000) break;
        }
        BigInt vnext = evalF(next, steps);
        if (vlo.sign == 0) return cur;
        if (vnext.sign == 0) return next;
        if (vlo.sign != vnext.sign) {
            return bisectRoot(cur, next, vlo, steps);
        }
        cur = next;
        vlo = vnext;
        ++guard;
        if (guard > 2000) break;
    }
    return cur;
}

int main() {
    const int Nmax = 14;
    std::vector<BigInt> avals;
    avals.push_back(makeOne()); // a(1)
    for (int n = 2; n <= Nmax; ++n) {
        BigInt pred;
        if (n == 2) {
            pred = makeHalf();
        } else {
            BigInt dprev = subSigned(avals.back(), avals[avals.size() - 2]);
            // pred = dprev / 7.285, computed as (dprev*1000)/7285
            pred = divSmall(mulSmall(dprev, 1000), 7285).q;
        }
        BigInt root = findNext(avals.back(), n, pred);
        avals.push_back(root);
    }

    // steps.csv for n = 1..10
    {
        std::ofstream out("steps.csv");
        out << "n,a,delta\n";
        for (int n = 1; n <= 10; ++n) {
            std::string astr = decimalString(avals[n - 1], 30);
            std::string dstr;
            if (n <= 2) {
                dstr = "0";
            } else {
                BigInt num = subSigned(avals[n - 2], avals[n - 3]);
                BigInt den = subSigned(avals[n - 1], avals[n - 2]);
                dstr = ratioDecimal(num, den, 20);
            }
            out << n << ',' << astr << ',' << dstr << '\n';
        }
    }

    // Limits from the last computed terms (n = 12,13,14 for delta,
    // n = 14 for a).
    std::string d12 = ratioDecimal(subSigned(avals[10], avals[9]),
                                   subSigned(avals[11], avals[10]), 20);
    std::string d13 = ratioDecimal(subSigned(avals[11], avals[10]),
                                   subSigned(avals[12], avals[11]), 20);
    std::string d14 = ratioDecimal(subSigned(avals[12], avals[11]),
                                   subSigned(avals[13], avals[12]), 20);
    long double x0 = std::stold(d12);
    long double x1 = std::stold(d13);
    long double x2 = std::stold(d14);
    long double deltaLimit =
        x2 - (x2 - x1) * (x2 - x1) / (x2 - 2.0L * x1 + x0);
    long double a13 = std::stold(decimalString(avals[12], 30));
    long double a14 = std::stold(decimalString(avals[13], 30));
    long double limitA = a14 + (a14 - a13) / (x2 - 1.0L);

    {
        std::ofstream out("results.json");
        std::ostringstream ds;
        ds << std::fixed << std::setprecision(12) << deltaLimit;
        std::ostringstream ls;
        ls << std::fixed << std::setprecision(15) << limitA;
        out << "{\"delta\": " << ds.str() << ", \"limit\": " << ls.str()
            << "}\n";
    }
    return 0;
}
