#include <cstdint>
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <cmath>
#include <utility>

// Fixed-point arithmetic with PREC fractional bits.
// Value = sign * mag * 2^{-PREC}.  All numbers encountered lie in [-2,2].

const int PREC = 384;

struct BigUint {
    std::vector<std::uint64_t> v; // little endian
};

static void normalize(BigUint &a) {
    while (!a.v.empty() && a.v.back() == 0) a.v.pop_back();
}

static bool isZero(const BigUint &a) {
    return a.v.empty();
}

static int cmpBig(const BigUint &a, const BigUint &b) {
    if (a.v.size() != b.v.size()) return a.v.size() < b.v.size() ? -1 : 1;
    for (std::size_t i = a.v.size(); i > 0; --i) {
        std::uint64_t av = a.v[i - 1];
        std::uint64_t bv = b.v[i - 1];
        if (av != bv) return av < bv ? -1 : 1;
    }
    return 0;
}

static BigUint addBig(const BigUint &a, const BigUint &b) {
    BigUint r;
    std::size_t n = a.v.size() > b.v.size() ? a.v.size() : b.v.size();
    r.v.assign(n, 0);
    unsigned __int128 carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
        unsigned __int128 av = i < a.v.size() ? a.v[i] : 0;
        unsigned __int128 bv = i < b.v.size() ? b.v[i] : 0;
        unsigned __int128 cur = av + bv + carry;
        r.v[i] = static_cast<std::uint64_t>(cur);
        carry = cur >> 64;
    }
    if (carry) r.v.push_back(static_cast<std::uint64_t>(carry));
    normalize(r);
    return r;
}

static BigUint subBig(const BigUint &a, const BigUint &b) { // requires a >= b
    BigUint r;
    r.v.assign(a.v.size(), 0);
    std::int64_t borrow = 0;
    for (std::size_t i = 0; i < a.v.size(); ++i) {
        __int128 av = static_cast<__int128>(a.v[i]);
        __int128 bv = i < b.v.size() ? static_cast<__int128>(b.v[i]) : 0;
        __int128 diff = av - bv - borrow;
        if (diff < 0) {
            diff += (__int128(1) << 64);
            borrow = 1;
        } else {
            borrow = 0;
        }
        r.v[i] = static_cast<std::uint64_t>(diff);
    }
    normalize(r);
    return r;
}

static BigUint mulBig(const BigUint &a, const BigUint &b) {
    if (isZero(a) || isZero(b)) return BigUint{};
    BigUint r;
    r.v.assign(a.v.size() + b.v.size(), 0);
    for (std::size_t i = 0; i < a.v.size(); ++i) {
        unsigned __int128 carry = 0;
        for (std::size_t j = 0; j < b.v.size(); ++j) {
            unsigned __int128 cur = static_cast<unsigned __int128>(a.v[i]) * b.v[j] + r.v[i + j] + carry;
            r.v[i + j] = static_cast<std::uint64_t>(cur);
            carry = cur >> 64;
        }
        r.v[i + b.v.size()] = static_cast<std::uint64_t>(static_cast<unsigned __int128>(r.v[i + b.v.size()]) + carry);
    }
    normalize(r);
    return r;
}

static BigUint shiftLeftBig(const BigUint &a, int bits) {
    if (isZero(a)) return BigUint{};
    int wordShift = bits / 64;
    int bitShift = bits % 64;
    BigUint r;
    r.v.assign(wordShift, 0);
    if (bitShift == 0) {
        r.v.insert(r.v.end(), a.v.begin(), a.v.end());
    } else {
        unsigned __int128 carry = 0;
        for (std::size_t i = 0; i < a.v.size(); ++i) {
            unsigned __int128 cur = static_cast<unsigned __int128>(a.v[i]) << bitShift | carry;
            r.v.push_back(static_cast<std::uint64_t>(cur));
            carry = cur >> 64;
        }
        if (carry) r.v.push_back(static_cast<std::uint64_t>(carry));
    }
    normalize(r);
    return r;
}

static BigUint shiftRightBig(const BigUint &a, int bits) {
    if (isZero(a)) return BigUint{};
    int wordShift = bits / 64;
    int bitShift = bits % 64;
    if (wordShift >= static_cast<int>(a.v.size())) return BigUint{};
    BigUint r;
    r.v.reserve(a.v.size() - static_cast<std::size_t>(wordShift));
    for (std::size_t i = static_cast<std::size_t>(wordShift); i < a.v.size(); ++i) {
        std::uint64_t low = a.v[i] >> bitShift;
        std::uint64_t high = 0;
        if (bitShift != 0 && i + 1 < a.v.size()) high = a.v[i + 1] << (64 - bitShift);
        r.v.push_back(low | high);
    }
    normalize(r);
    return r;
}

static bool getBit(const BigUint &a, int idx) {
    std::size_t limb = static_cast<std::size_t>(idx / 64);
    if (limb >= a.v.size()) return false;
    return ((a.v[limb] >> (idx % 64)) & 1ULL) != 0;
}

static BigUint mulSmallBig(const BigUint &a, std::uint64_t m) {
    if (isZero(a) || m == 0) return BigUint{};
    BigUint r;
    r.v.reserve(a.v.size() + 1);
    unsigned __int128 carry = 0;
    for (std::size_t i = 0; i < a.v.size(); ++i) {
        unsigned __int128 cur = static_cast<unsigned __int128>(a.v[i]) * m + carry;
        r.v.push_back(static_cast<std::uint64_t>(cur));
        carry = cur >> 64;
    }
    if (carry) r.v.push_back(static_cast<std::uint64_t>(carry));
    normalize(r);
    return r;
}

static std::pair<BigUint, std::uint64_t> divSmallBig(const BigUint &a, std::uint64_t d) {
    BigUint r;
    r.v.assign(a.v.size(), 0);
    unsigned __int128 rem = 0;
    for (std::size_t i = a.v.size(); i > 0; --i) {
        unsigned __int128 cur = (rem << 64) | a.v[i - 1];
        r.v[i - 1] = static_cast<std::uint64_t>(cur / d);
        rem = cur % d;
    }
    normalize(r);
    return {r, static_cast<std::uint64_t>(rem)};
}

static BigUint fromUint64(std::uint64_t x) {
    if (x == 0) return BigUint{};
    BigUint r;
    r.v.push_back(x);
    return r;
}

struct Fixed {
    int sign = 0; // -1, 0, 1
    BigUint mag;  // |value| * 2^PREC
};

static Fixed makeZero() { return Fixed{}; }

static Fixed makeInt(int x) {
    if (x == 0) return Fixed{};
    Fixed r;
    r.sign = x > 0 ? 1 : -1;
    r.mag = shiftLeftBig(fromUint64(static_cast<std::uint64_t>(x > 0 ? x : -x)), PREC);
    return r;
}

static Fixed negFixed(const Fixed &a) {
    Fixed r = a;
    r.sign = -r.sign;
    return r;
}

static Fixed addFixed(const Fixed &a, const Fixed &b) {
    if (a.sign == 0) return b;
    if (b.sign == 0) return a;
    if (a.sign == b.sign) {
        Fixed r;
        r.sign = a.sign;
        r.mag = addBig(a.mag, b.mag);
        return r;
    }
    int c = cmpBig(a.mag, b.mag);
    if (c == 0) return Fixed{};
    Fixed r;
    if (c > 0) {
        r.sign = a.sign;
        r.mag = subBig(a.mag, b.mag);
    } else {
        r.sign = b.sign;
        r.mag = subBig(b.mag, a.mag);
    }
    return r;
}

static Fixed subFixed(const Fixed &a, const Fixed &b) {
    return addFixed(a, negFixed(b));
}

static Fixed mulFixed(const Fixed &a, const Fixed &b) {
    if (a.sign == 0 || b.sign == 0) return Fixed{};
    Fixed r;
    r.sign = a.sign * b.sign;
    r.mag = shiftRightBig(mulBig(a.mag, b.mag), PREC);
    return r;
}

static Fixed divSmallFixed(const Fixed &a, std::uint64_t d) {
    if (a.sign == 0) return Fixed{};
    Fixed r;
    r.sign = a.sign;
    r.mag = divSmallBig(a.mag, d).first;
    return r;
}

static Fixed mulSmallFixed(const Fixed &a, std::uint64_t m) {
    if (a.sign == 0 || m == 0) return Fixed{};
    Fixed r;
    r.sign = a.sign;
    r.mag = mulSmallBig(a.mag, m);
    return r;
}

static Fixed midpointFixed(const Fixed &lo, const Fixed &hi) {
    Fixed s = addFixed(lo, hi);
    if (s.sign == 0) return s;
    Fixed r;
    r.sign = s.sign;
    r.mag = shiftRightBig(s.mag, 1);
    return r;
}

static Fixed evaluate(int N, const Fixed &a) {
    Fixed one = makeInt(1);
    Fixed x = makeZero();
    for (int k = 0; k < N; ++k) {
        Fixed x2 = mulFixed(x, x);
        Fixed x4 = mulFixed(x2, x2);
        Fixed prod = mulFixed(a, x4);
        x = subFixed(one, prod);
    }
    return x;
}

// Print a Fixed value with exactly 30 decimal places.
static std::string formatA30(const Fixed &v) {
    // S = round(|v| * 10^30)
    BigUint num = v.mag;
    for (int i = 0; i < 30; ++i) num = mulSmallBig(num, 10ULL);
    BigUint scaled = shiftRightBig(num, PREC);
    if (getBit(num, PREC - 1)) {
        BigUint one = fromUint64(1ULL);
        scaled = addBig(scaled, one);
    }
    // Convert scaled to decimal string.
    std::vector<std::uint64_t> groups;
    BigUint cur = scaled;
    while (!isZero(cur)) {
        std::pair<BigUint, std::uint64_t> q = divSmallBig(cur, 1000000000ULL);
        groups.push_back(q.second);
        cur = q.first;
    }
    if (groups.empty()) groups.push_back(0ULL);
    std::string digits;
    {
        std::ostringstream oss;
        oss << groups.back();
        digits = oss.str();
        for (std::size_t i = groups.size() - 1; i > 0; --i) {
            std::ostringstream oss;
            oss << std::setw(9) << std::setfill('0') << groups[i - 1];
            digits += oss.str();
        }
    }
    if (digits.size() < 31) digits = std::string(31 - digits.size(), '0') + digits;
    std::string intPart = digits.substr(0, digits.size() - 30);
    std::string fracPart = digits.substr(digits.size() - 30);
    return intPart + "." + fracPart;
}

// Delta = numMag / denMag with 15 decimal places (truncated, error < 1e-15).
static std::string formatDelta(const BigUint &num, const BigUint &den) {
    int intPart = 0;
    BigUint rem = num;
    for (int d = 9; d >= 1; --d) {
        BigUint cand = mulSmallBig(den, static_cast<std::uint64_t>(d));
        if (cmpBig(cand, num) <= 0) {
            intPart = d;
            rem = subBig(num, cand);
            break;
        }
    }
    std::string out = std::to_string(intPart) + ".";
    for (int k = 0; k < 15; ++k) {
        rem = mulSmallBig(rem, 10ULL);
        int digit = 0;
        for (int d = 9; d >= 1; --d) {
            BigUint cand = mulSmallBig(den, static_cast<std::uint64_t>(d));
            if (cmpBig(cand, rem) <= 0) {
                digit = d;
                rem = subBig(rem, cand);
                break;
            }
        }
        out += static_cast<char>('0' + digit);
    }
    return out;
}

int main() {
    std::vector<Fixed> avals(11); // 1-indexed, avals[1..10]
    avals[1] = makeInt(1);

    for (int n = 2; n <= 10; ++n) {
        int N = 1 << n;
        Fixed step;
        if (n == 2) {
            // 0.001 = 2^PREC / 1000
            BigUint oneShift = shiftLeftBig(fromUint64(1ULL), PREC);
            Fixed r;
            r.sign = 1;
            r.mag = divSmallBig(oneShift, 1000ULL).first;
            step = r;
        } else {
            Fixed prevGap = subFixed(avals[n - 1], avals[n - 2]);
            step = divSmallFixed(prevGap, 200ULL);
        }
        Fixed eps = divSmallFixed(step, 10ULL);
        Fixed prevA = addFixed(avals[n - 1], eps);
        int prevSign = evaluate(N, prevA).sign;
        Fixed lo;
        Fixed hi;
        int loSign = prevSign;
        bool found = false;
        for (int i = 1; i <= 2000; ++i) {
            Fixed cand = addFixed(avals[n - 1], mulSmallFixed(step, static_cast<std::uint64_t>(i)));
            int s = evaluate(N, cand).sign;
            if (s == 0) {
                lo = cand;
                hi = cand;
                found = true;
                break;
            }
            if (prevSign != 0 && s != 0 && s != prevSign) {
                lo = prevA;
                hi = cand;
                loSign = prevSign;
                found = true;
                break;
            }
            prevA = cand;
            prevSign = s;
        }
        if (!found) {
            std::cerr << "no bracket for n=" << n << "\n";
            return 1;
        }
        if (!(lo.sign == 0 && isZero(lo.mag) && hi.sign == 0 && isZero(hi.mag)) && cmpBig(lo.mag, hi.mag) != 0) {
            // Bisection; if lo==hi (exact hit) skip.
            if (!(lo.sign == hi.sign && cmpBig(lo.mag, hi.mag) == 0)) {
                for (int iter = 0; iter < 140; ++iter) {
                    Fixed mid = midpointFixed(lo, hi);
                    int s = evaluate(N, mid).sign;
                    if (s == 0) {
                        lo = mid;
                        hi = mid;
                        break;
                    }
                    if (s == loSign) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
            }
        }
        avals[n] = midpointFixed(lo, hi);
    }

    // steps.csv
    std::vector<std::string> aStr(11);
    std::vector<std::string> dStr(11);
    for (int n = 1; n <= 10; ++n) aStr[n] = formatA30(avals[n]);
    for (int n = 3; n <= 10; ++n) {
        Fixed gapPrev = subFixed(avals[n - 1], avals[n - 2]);
        Fixed gapCurr = subFixed(avals[n], avals[n - 1]);
        dStr[n] = formatDelta(gapPrev.mag, gapCurr.mag);
    }
    {
        std::ofstream out("steps.csv");
        out << "n,a,delta\n";
        for (int n = 1; n <= 10; ++n) {
            out << n << "," << aStr[n] << ",";
            if (n <= 2) out << "0\n";
            else out << dStr[n] << "\n";
        }
    }

    // Limits via extrapolation from the last three deltas.
    // delta_n = D + C * r^n  (single-exponential correction).
    long double d8 = std::stold(dStr[8]);
    long double d9 = std::stold(dStr[9]);
    long double d10 = std::stold(dStr[10]);
    long double r = (d10 - d9) / (d9 - d8);
    long double Dlim = (d10 - r * d9) / (1.0L - r);
    long double A9 = std::stold(aStr[9]);
    long double A10 = std::stold(aStr[10]);
    long double gap = A10 - A9;
    long double dn = d10;
    long double tail = 0.0L;
    for (int i = 0; i < 60; ++i) {
        dn = Dlim + (dn - Dlim) * r;
        gap /= dn;
        tail += gap;
        if (gap < 1e-20L) break;
    }
    long double limitA = A10 + tail;
    {
        std::ofstream out("results.json");
        out << "{\"delta\": " << std::fixed << std::setprecision(12) << Dlim
            << ", \"limit\": " << std::fixed << std::setprecision(15) << limitA << "}\n";
    }
    return 0;
}
