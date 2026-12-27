#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

struct Fixed {
    int sign; // -1, 0, 1
    std::array<unsigned long long, 5> m; // magnitude, little endian, value = sign * mag / 2^256
    Fixed() : sign(0), m{} {}
};

static Fixed makeZero() {
    Fixed r;
    r.sign = 0;
    r.m.fill(0);
    return r;
}

static Fixed makeInt(long long v) {
    Fixed r;
    if (v == 0) {
        return makeZero();
    }
    r.sign = (v < 0) ? -1 : 1;
    unsigned long long av = (v < 0) ? static_cast<unsigned long long>(-v) : static_cast<unsigned long long>(v);
    r.m.fill(0);
    r.m[4] = av; // mag = v * 2^256
    return r;
}

static bool isZero(const Fixed &f) { return f.sign == 0; }

static int cmpMag(const Fixed &a, const Fixed &b) {
    for (int i = 4; i >= 0; --i) {
        if (a.m[i] != b.m[i]) {
            return (a.m[i] > b.m[i]) ? 1 : -1;
        }
    }
    return 0;
}

static std::array<unsigned long long, 5> addMag(const std::array<unsigned long long, 5> &a,
                                               const std::array<unsigned long long, 5> &b) {
    std::array<unsigned long long, 5> r{};
    unsigned __int128 carry = 0;
    for (int i = 0; i < 5; ++i) {
        unsigned __int128 cur = static_cast<unsigned __int128>(a[i]) + static_cast<unsigned __int128>(b[i]) + carry;
        r[i] = static_cast<unsigned long long>(cur);
        carry = cur >> 64;
    }
    return r;
}

static std::array<unsigned long long, 5> subMag(const std::array<unsigned long long, 5> &a,
                                               const std::array<unsigned long long, 5> &b) {
    // assume a >= b
    std::array<unsigned long long, 5> r{};
    long long borrow = 0;
    for (int i = 0; i < 5; ++i) {
        unsigned __int128 av = static_cast<unsigned __int128>(a[i]);
        unsigned __int128 bv = static_cast<unsigned __int128>(b[i]) + static_cast<unsigned __int128>(static_cast<unsigned long long>(borrow));
        if (av >= bv) {
            r[i] = static_cast<unsigned long long>(av - bv);
            borrow = 0;
        } else {
            r[i] = static_cast<unsigned long long>((av + (static_cast<unsigned __int128>(1) << 64)) - bv);
            borrow = 1;
        }
    }
    return r;
}

static Fixed addSigned(const Fixed &a, const Fixed &b) {
    if (isZero(a)) return b;
    if (isZero(b)) return a;
    if (a.sign == b.sign) {
        Fixed r;
        r.sign = a.sign;
        r.m = addMag(a.m, b.m);
        if (r.m == std::array<unsigned long long, 5>{}) {
            r.sign = 0;
        }
        return r;
    }
    int c = cmpMag(a, b);
    if (c == 0) return makeZero();
    if (c > 0) {
        Fixed r;
        r.sign = a.sign;
        r.m = subMag(a.m, b.m);
        return r;
    } else {
        Fixed r;
        r.sign = b.sign;
        r.m = subMag(b.m, a.m);
        return r;
    }
}

static Fixed negFixed(const Fixed &a) {
    Fixed r = a;
    if (r.sign != 0) r.sign = -r.sign;
    return r;
}

static Fixed subSigned(const Fixed &a, const Fixed &b) {
    return addSigned(a, negFixed(b));
}

static Fixed mulFixed(const Fixed &a, const Fixed &b) {
    if (isZero(a) || isZero(b)) return makeZero();
    std::array<unsigned long long, 9> p{};
    p.fill(0);
    for (int i = 0; i < 5; ++i) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < 5; ++j) {
            unsigned __int128 cur = static_cast<unsigned __int128>(a.m[i]) * static_cast<unsigned __int128>(b.m[j]) +
                                   static_cast<unsigned __int128>(p[i + j]) + carry;
            p[i + j] = static_cast<unsigned long long>(cur);
            carry = cur >> 64;
        }
        int pos = i + 5;
        while (carry != 0 && pos < 9) {
            unsigned __int128 cur = static_cast<unsigned __int128>(p[pos]) + carry;
            p[pos] = static_cast<unsigned long long>(cur);
            carry = cur >> 64;
            ++pos;
        }
    }
    Fixed r;
    r.sign = a.sign * b.sign;
    r.m = {p[4], p[5], p[6], p[7], p[8]};
    if (r.m == std::array<unsigned long long, 5>{}) {
        r.sign = 0;
    }
    return r;
}

static Fixed divBySmall(const Fixed &a, unsigned long long d) {
    if (isZero(a)) return makeZero();
    Fixed r;
    r.sign = a.sign;
    r.m.fill(0);
    unsigned __int128 rem = 0;
    for (int i = 4; i >= 0; --i) {
        unsigned __int128 cur = (rem << 64) | static_cast<unsigned __int128>(a.m[i]);
        r.m[i] = static_cast<unsigned long long>(cur / d);
        rem = cur % d;
    }
    if (r.m == std::array<unsigned long long, 5>{}) {
        r.sign = 0;
    }
    return r;
}

static Fixed shiftRight1(const Fixed &a) {
    if (isZero(a)) return makeZero();
    Fixed r;
    r.sign = a.sign;
    for (int i = 0; i < 5; ++i) {
        unsigned long long low = a.m[i] >> 1;
        unsigned long long high = (i < 4) ? (a.m[i + 1] << 63) : 0ULL;
        r.m[i] = low | high;
    }
    if (r.m == std::array<unsigned long long, 5>{}) {
        r.sign = 0;
    }
    return r;
}

static int cmpFixed(const Fixed &a, const Fixed &b) {
    if (a.sign != b.sign) return (a.sign > b.sign) ? 1 : -1;
    if (a.sign == 0) return 0;
    int c = cmpMag(a, b);
    return (a.sign > 0) ? c : -c;
}

static Fixed absFixed(const Fixed &a) {
    Fixed r = a;
    if (r.sign < 0) r.sign = 1;
    return r;
}

static std::string toDecimal(const Fixed &f, int places) {
    std::string out;
    if (f.sign < 0) out += '-';
    unsigned long long intPart = f.m[4];
    out += std::to_string(intPart);
    out += '.';
    std::array<unsigned long long, 5> r{};
    r.fill(0);
    for (int i = 0; i < 4; ++i) r[i] = f.m[i];
    r[4] = 0;
    for (int p = 0; p < places; ++p) {
        unsigned __int128 carry = 0;
        for (int i = 0; i < 5; ++i) {
            unsigned __int128 cur = static_cast<unsigned __int128>(r[i]) * 10 + carry;
            r[i] = static_cast<unsigned long long>(cur);
            carry = cur >> 64;
        }
        unsigned long long digit = r[4];
        r[4] = 0;
        out += static_cast<char>('0' + static_cast<int>(digit));
    }
    return out;
}

static Fixed divideFixed(const Fixed &num, const Fixed &den) {
    // num and den positive, returns num/den as Fixed
    std::array<unsigned long long, 6> R{};
    R.fill(0);
    std::array<unsigned long long, 9> Q{};
    Q.fill(0);
    std::array<unsigned long long, 6> D{};
    D.fill(0);
    for (int i = 0; i < 5; ++i) D[i] = den.m[i];
    for (int p = 511; p >= 0; --p) {
        std::array<unsigned long long, 6> old = R;
        for (int i = 0; i < 6; ++i) {
            unsigned long long low = old[i] << 1;
            unsigned long long high = (i > 0) ? (old[i - 1] >> 63) : 0ULL;
            R[i] = low | high;
        }
        int bit = 0;
        if (p >= 256) {
            int q = p - 256;
            bit = static_cast<int>((num.m[q / 64] >> (q % 64)) & 1ULL);
        }
        R[0] |= static_cast<unsigned long long>(bit);
        // compare R >= D
        bool ge = false;
        for (int i = 5; i >= 0; --i) {
            if (R[i] != D[i]) {
                ge = (R[i] > D[i]);
                break;
            }
        }
        if (ge) {
            // R -= D
            long long borrow = 0;
            for (int i = 0; i < 6; ++i) {
                unsigned __int128 av = static_cast<unsigned __int128>(R[i]);
                unsigned __int128 bv = static_cast<unsigned __int128>(D[i]) + static_cast<unsigned __int128>(static_cast<unsigned long long>(borrow));
                if (av >= bv) {
                    R[i] = static_cast<unsigned long long>(av - bv);
                    borrow = 0;
                } else {
                    R[i] = static_cast<unsigned long long>((av + (static_cast<unsigned __int128>(1) << 64)) - bv);
                    borrow = 1;
                }
            }
            Q[p / 64] |= (1ULL << (p % 64));
        }
    }
    Fixed res;
    res.sign = 1;
    res.m = {Q[0], Q[1], Q[2], Q[3], Q[4]};
    if (res.m == std::array<unsigned long long, 5>{}) {
        res.sign = 0;
    }
    return res;
}

static int evalSign(const Fixed &a, int k) {
    Fixed one = makeInt(1);
    Fixed x = makeZero();
    for (int i = 0; i < k; ++i) {
        Fixed x2 = mulFixed(x, x);
        Fixed x4 = mulFixed(x2, x2);
        Fixed ax4 = mulFixed(a, x4);
        x = subSigned(one, ax4);
    }
    return x.sign;
}

static Fixed evalValue(const Fixed &a, int k) {
    Fixed one = makeInt(1);
    Fixed x = makeZero();
    for (int i = 0; i < k; ++i) {
        Fixed x2 = mulFixed(x, x);
        Fixed x4 = mulFixed(x2, x2);
        Fixed ax4 = mulFixed(a, x4);
        x = subSigned(one, ax4);
    }
    return x;
}

static long double fixedToLongDouble(const Fixed &f) {
    if (f.sign == 0) return 0.0L;
    long double v = 0.0L;
    for (int i = 0; i < 5; ++i) {
        if (f.m[i] != 0) {
            v += static_cast<long double>(f.m[i]) * ldexpl(1.0L, 64 * i - 256);
        }
    }
    return (f.sign > 0) ? v : -v;
}

static Fixed findA(int n, const Fixed &prevA, const Fixed &prevPrevA) {
    int k = 1 << n;
    Fixed step;
    Fixed start;
    if (n == 2) {
        step = divBySmall(makeInt(1), 100ULL);
        start = addSigned(prevA, step);
    } else {
        Fixed dprev = subSigned(prevA, prevPrevA);
        step = divBySmall(dprev, 200ULL);
        start = addSigned(prevA, step);
    }
    Fixed prevSample = start;
    int prevSign = evalSign(prevSample, k);
    while (true) {
        Fixed currSample = addSigned(prevSample, step);
        int currSign = evalSign(currSample, k);
        Fixed lo;
        Fixed hi;
        int loSign = prevSign;
        bool haveBracket = false;
        if (currSign == 0) {
            lo = prevSample;
            hi = currSample;
            haveBracket = true;
        } else if (prevSign != 0 && currSign != 0 && currSign != prevSign) {
            lo = prevSample;
            hi = currSample;
            haveBracket = true;
        }
        if (!haveBracket) {
            prevSample = currSample;
            prevSign = currSign;
            continue;
        }
        Fixed mid = lo;
        for (int iter = 0; iter < 90; ++iter) {
            Fixed sum = addSigned(lo, hi);
            mid = shiftRight1(sum);
            if (cmpFixed(mid, lo) == 0 || cmpFixed(mid, hi) == 0) {
                break;
            }
            int s = evalSign(mid, k);
            if (s == 0) {
                lo = mid;
                hi = mid;
                break;
            } else if (s == loSign) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        // candidate is mid (or average of lo/hi)
        Fixed candidate = shiftRight1(addSigned(lo, hi));
        if (cmpFixed(candidate, lo) == 0 || cmpFixed(candidate, hi) == 0) {
            candidate = lo;
        }
        // Check early return: x_{k/2} should not be (near) zero
        Fixed halfVal = evalValue(candidate, k / 2);
        Fixed threshold = divBySmall(makeInt(1), 1000000000000ULL);
        bool early = (cmpFixed(absFixed(halfVal), threshold) < 0);
        if (!early) {
            return candidate;
        }
        // Resume scanning from hi
        prevSample = hi;
        prevSign = evalSign(prevSample, k);
        if (prevSign == 0) {
            prevSign = 1; // should not happen; move forward
            prevSample = addSigned(prevSample, step);
            prevSign = evalSign(prevSample, k);
        }
    }
}

int main() {
    std::array<Fixed, 10> avals{};
    avals[0] = makeInt(1);
    for (int n = 2; n <= 10; ++n) {
        Fixed prevPrev = (n >= 3) ? avals[n - 3] : avals[0];
        // For n=2, prevPrev unused except dummy; findA handles n==2 specially
        avals[n - 1] = findA(n, avals[n - 2], prevPrev);
    }
    std::array<Fixed, 11> deltas{};
    for (int n = 3; n <= 10; ++n) {
        Fixed num = subSigned(avals[n - 2], avals[n - 3]);
        Fixed den = subSigned(avals[n - 1], avals[n - 2]);
        deltas[n] = divideFixed(num, den);
    }
    // Write steps.csv
    {
        std::ofstream out("steps.csv");
        out << "n,a,delta\n";
        for (int n = 1; n <= 10; ++n) {
            out << n << ',' << toDecimal(avals[n - 1], 30);
            if (n <= 2) {
                out << ",0\n";
            } else {
                out << ',' << toDecimal(deltas[n], 15) << '\n';
            }
        }
    }
    // Limits by extrapolation from last three deltas
    long double d8 = fixedToLongDouble(deltas[8]);
    long double d9 = fixedToLongDouble(deltas[9]);
    long double d10 = fixedToLongDouble(deltas[10]);
    long double r = (d10 - d9) / (d9 - d8);
    long double deltaLimit = d10 + (d10 - d9) * r / (1.0L - r);
    long double a10 = fixedToLongDouble(avals[9]);
    long double a9 = fixedToLongDouble(avals[8]);
    long double limitA = a10 + (a10 - a9) / (deltaLimit - 1.0L);
    {
        std::ofstream out("results.json");
        out << std::fixed << std::setprecision(10) << "{\"delta\": " << deltaLimit;
        out << std::fixed << std::setprecision(15) << ", \"limit\": " << limitA << "}\n";
    }
    return 0;
}
