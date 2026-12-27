#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

// Fixed-point arithmetic: value = signed magnitude / 10^90.
// Magnitude is stored in 12 limbs, base 10^9 (108 decimal digits max),
// scale is 10 limbs (90 decimal digits). This gives far more than the
// 30 decimal places needed.

const int LIMBS = 12;
const int SCALE_LIMBS = 10;
const uint32_t BASE = 1000000000U;

struct Fixed {
    bool neg = false;
    std::array<uint32_t, LIMBS> mag{};
    Fixed() : neg(false), mag{} {}
};

int cmpMag(const std::array<uint32_t, LIMBS>& a,
           const std::array<uint32_t, LIMBS>& b) {
    for (int i = LIMBS - 1; i >= 0; --i) {
        if (a[i] != b[i]) {
            return a[i] > b[i] ? 1 : -1;
        }
    }
    return 0;
}

std::array<uint32_t, LIMBS> addMag(const std::array<uint32_t, LIMBS>& a,
                                   const std::array<uint32_t, LIMBS>& b) {
    std::array<uint32_t, LIMBS> r{};
    uint64_t carry = 0;
    for (int i = 0; i < LIMBS; ++i) {
        uint64_t s = static_cast<uint64_t>(a[i]) + static_cast<uint64_t>(b[i]) + carry;
        r[i] = static_cast<uint32_t>(s % BASE);
        carry = s / BASE;
    }
    return r;
}

// Requires a >= b in magnitude.
std::array<uint32_t, LIMBS> subMag(const std::array<uint32_t, LIMBS>& a,
                                   const std::array<uint32_t, LIMBS>& b) {
    std::array<uint32_t, LIMBS> r{};
    int64_t borrow = 0;
    for (int i = 0; i < LIMBS; ++i) {
        int64_t d = static_cast<int64_t>(a[i]) - static_cast<int64_t>(b[i]) - borrow;
        if (d < 0) {
            d += BASE;
            borrow = 1;
        } else {
            borrow = 0;
        }
        r[i] = static_cast<uint32_t>(d);
    }
    return r;
}

bool isZero(const Fixed& x) {
    for (uint32_t v : x.mag) {
        if (v != 0U) return false;
    }
    return true;
}

int cmpFixed(const Fixed& a, const Fixed& b) {
    bool az = isZero(a);
    bool bz = isZero(b);
    if (az && bz) return 0;
    if (az) return b.neg ? 1 : -1;
    if (bz) return a.neg ? -1 : 1;
    if (a.neg != b.neg) return a.neg ? -1 : 1;
    int c = cmpMag(a.mag, b.mag);
    return a.neg ? -c : c;
}

Fixed addFixed(const Fixed& a, const Fixed& b) {
    Fixed r;
    if (a.neg == b.neg) {
        r.mag = addMag(a.mag, b.mag);
        r.neg = a.neg;
    } else {
        int c = cmpMag(a.mag, b.mag);
        if (c == 0) {
            r.mag.fill(0);
            r.neg = false;
        } else if (c > 0) {
            r.mag = subMag(a.mag, b.mag);
            r.neg = a.neg;
        } else {
            r.mag = subMag(b.mag, a.mag);
            r.neg = b.neg;
        }
    }
    if (isZero(r)) r.neg = false;
    return r;
}

Fixed negFixed(const Fixed& a) {
    Fixed r = a;
    if (!isZero(r)) r.neg = !r.neg;
    return r;
}

Fixed subFixed(const Fixed& a, const Fixed& b) {
    return addFixed(a, negFixed(b));
}

Fixed mulFixed(const Fixed& a, const Fixed& b) {
    // Product of magnitudes: up to 24 limbs.
    std::array<uint64_t, 2 * LIMBS> prod{};
    prod.fill(0);
    for (int i = 0; i < LIMBS; ++i) {
        uint64_t carry = 0;
        for (int j = 0; j < LIMBS; ++j) {
            uint64_t cur = prod[i + j] + static_cast<uint64_t>(a.mag[i]) * static_cast<uint64_t>(b.mag[j]) + carry;
            prod[i + j] = cur % BASE;
            carry = cur / BASE;
        }
        prod[i + LIMBS] += carry;
    }
    // Divide by scale (10^90 = BASE^10): drop low SCALE_LIMBS limbs,
    // rounding up if dropped part >= half of scale.
    bool roundUp = false;
    if (prod[SCALE_LIMBS - 1] > 500000000ULL) {
        roundUp = true;
    } else if (prod[SCALE_LIMBS - 1] == 500000000ULL) {
        for (int i = 0; i < SCALE_LIMBS - 1; ++i) {
            if (prod[i] != 0ULL) {
                roundUp = true;
                break;
            }
        }
    }
    Fixed r;
    for (int i = 0; i < LIMBS; ++i) {
        r.mag[i] = static_cast<uint32_t>(prod[i + SCALE_LIMBS]);
    }
    if (roundUp) {
        uint64_t carry = 1;
        for (int i = 0; i < LIMBS && carry != 0; ++i) {
            uint64_t s = static_cast<uint64_t>(r.mag[i]) + carry;
            r.mag[i] = static_cast<uint32_t>(s % BASE);
            carry = s / BASE;
        }
    }
    r.neg = (a.neg != b.neg);
    if (isZero(r)) r.neg = false;
    return r;
}

Fixed divSmall(const Fixed& a, uint32_t d) {
    Fixed r = a;
    uint64_t rem = 0;
    for (int i = LIMBS - 1; i >= 0; --i) {
        uint64_t cur = rem * BASE + r.mag[i];
        r.mag[i] = static_cast<uint32_t>(cur / d);
        rem = cur % d;
    }
    if (isZero(r)) r.neg = false;
    return r;
}

Fixed fromInt(long long v) {
    Fixed r;
    if (v < 0) {
        r.neg = true;
        v = -v;
    }
    // Build magnitude = v * 10^90 by starting with v in limbs and shifting by 10 limbs.
    std::array<uint32_t, LIMBS> m{};
    uint64_t vv = static_cast<uint64_t>(v);
    m[0] = static_cast<uint32_t>(vv % BASE);
    vv /= BASE;
    if (vv != 0) m[1] = static_cast<uint32_t>(vv);
    // shift left by SCALE_LIMBS limbs
    std::array<uint32_t, LIMBS> shifted{};
    for (int i = SCALE_LIMBS; i < LIMBS; ++i) {
        shifted[i] = (i - SCALE_LIMBS < 2) ? m[i - SCALE_LIMBS] : 0U;
    }
    r.mag = shifted;
    if (isZero(r)) r.neg = false;
    return r;
}

Fixed oneFixed() {
    return fromInt(1);
}

long double toLongDouble(const Fixed& a) {
    long double v = 0.0L;
    for (int i = LIMBS - 1; i >= 0; --i) {
        v = v * 1000000000.0L + static_cast<long double>(a.mag[i]);
    }
    // Divide by 10^90 = (10^9)^10
    for (int i = 0; i < 10; ++i) v /= 1000000000.0L;
    return a.neg ? -v : v;
}

std::string format30(const Fixed& a) {
    // Decimal string of magnitude, padded to 108 digits; decimal point 90 digits from right.
    std::string digits;
    digits.reserve(LIMBS * 9);
    for (int i = LIMBS - 1; i >= 0; --i) {
        std::string part = std::to_string(a.mag[i]);
        digits += std::string(9 - part.size(), '0') + part;
    }
    // digits has 108 characters; integer part = first 18, fraction = last 90.
    std::string intPart = digits.substr(0, 108 - 90);
    std::string frac = digits.substr(108 - 90, 90);
    // Trim leading zeros in integer part, keep at least one digit.
    size_t first = intPart.find_first_not_of('0');
    if (first == std::string::npos) {
        intPart = "0";
    } else {
        intPart = intPart.substr(first);
    }
    std::string frac30 = frac.substr(0, 30);
    // Round up if 31st fractional digit >= '5'.
    if (frac.size() > 30 && frac[30] >= '5') {
        int carry = 1;
        for (int i = 29; i >= 0 && carry != 0; --i) {
            int d = (frac30[i] - '0') + carry;
            frac30[i] = static_cast<char>('0' + (d % 10));
            carry = d / 10;
        }
        if (carry != 0) {
            // Increment integer part.
            for (int i = static_cast<int>(intPart.size()) - 1; i >= 0 && carry != 0; --i) {
                int d = (intPart[static_cast<size_t>(i)] - '0') + carry;
                intPart[static_cast<size_t>(i)] = static_cast<char>('0' + (d % 10));
                carry = d / 10;
            }
            if (carry != 0) intPart = "1" + intPart;
        }
    }
    std::string out;
    if (a.neg) out += '-';
    out += intPart;
    out += '.';
    out += frac30;
    return out;
}

Fixed orbitF(const Fixed& a, int n) {
    Fixed x; // zero
    int steps = 1 << n;
    Fixed one = oneFixed();
    for (int i = 0; i < steps; ++i) {
        Fixed x2 = mulFixed(x, x);
        Fixed x4 = mulFixed(x2, x2);
        Fixed term = mulFixed(a, x4);
        x = subFixed(one, term);
    }
    return x;
}

int signOf(const Fixed& x) {
    if (isZero(x)) return 0;
    return x.neg ? -1 : 1;
}

int main() {
    std::vector<Fixed> avals(15); // index by n, 1..14
    avals[1] = oneFixed();

    for (int n = 2; n <= 14; ++n) {
        Fixed lo = avals[n - 1];
        Fixed step;
        if (n == 2) {
            step = divSmall(oneFixed(), 100); // 0.01
        } else {
            Fixed gap = subFixed(avals[n - 1], avals[n - 2]);
            step = divSmall(gap, 20);
        }
        Fixed cur = addFixed(lo, step);
        Fixed vcur = orbitF(cur, n);
        Fixed bracketLo = cur;
        Fixed bracketHi;
        Fixed vbracketLo = vcur;
        bool found = false;
        while (!found) {
            Fixed nxt = addFixed(cur, step);
            Fixed vnxt = orbitF(nxt, n);
            int s1 = signOf(vcur);
            int s2 = signOf(vnxt);
            if (s1 == 0) {
                bracketLo = cur;
                bracketHi = nxt;
                vbracketLo = vcur;
                found = true;
            } else if (s2 == 0 || (s1 != 0 && s2 != 0 && s1 != s2)) {
                bracketLo = cur;
                bracketHi = nxt;
                vbracketLo = vcur;
                found = true;
            }
            cur = nxt;
            vcur = vnxt;
        }
        // Bisection.
        Fixed blo = bracketLo;
        Fixed bhi = bracketHi;
        Fixed vlo = vbracketLo;
        for (int iter = 0; iter < 130; ++iter) {
            Fixed mid = divSmall(addFixed(blo, bhi), 2);
            if (cmpFixed(mid, blo) == 0 || cmpFixed(mid, bhi) == 0) break;
            Fixed vm = orbitF(mid, n);
            int sm = signOf(vm);
            if (sm == 0) {
                blo = mid;
                bhi = mid;
                break;
            }
            int sl = signOf(vlo);
            if (sl == 0 || sl == sm) {
                blo = mid;
                vlo = vm;
            } else {
                bhi = mid;
            }
        }
        avals[n] = divSmall(addFixed(blo, bhi), 2);
    }

    std::vector<long double> deltaLD(15, 0.0L);
    for (int n = 3; n <= 14; ++n) {
        long double num = toLongDouble(avals[n - 1]) - toLongDouble(avals[n - 2]);
        long double den = toLongDouble(avals[n]) - toLongDouble(avals[n - 1]);
        deltaLD[n] = num / den;
    }

    // Extrapolate delta limit from last three deltas (12,13,14) assuming
    // delta_n = D + C * r^n.
    long double d2 = deltaLD[13];
    long double d3 = deltaLD[14];
    long double d1 = deltaLD[12];
    long double r = (d3 - d2) / (d2 - d1);
    long double deltaLimit = d2 - (d3 - d2) / (r - 1.0L);
    long double aLimit = toLongDouble(avals[14]) +
        (toLongDouble(avals[14]) - toLongDouble(avals[13])) / (deltaLimit - 1.0L);

    {
        std::ofstream out("steps.csv");
        out << "n,a,delta\n";
        for (int n = 1; n <= 10; ++n) {
            out << n << ',' << format30(avals[n]) << ',';
            if (n <= 2) {
                out << "0\n";
            } else {
                out << std::fixed << std::setprecision(12) << static_cast<double>(deltaLD[n]) << '\n';
            }
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"delta\": " << std::fixed << std::setprecision(12)
            << static_cast<double>(deltaLimit) << ", \"limit\": "
            << std::fixed << std::setprecision(15) << static_cast<double>(aLimit) << "}\n";
    }
    return 0;
}
