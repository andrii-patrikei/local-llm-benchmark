#include <cstdint>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

// Fixed-point binary arithmetic with 200 fractional bits.
// Magnitude is stored in 8 little-endian uint32 limbs (256 bits).
// Values used here lie in [-2, 2]; the extra headroom is ample.

struct Big {
    bool neg = false;
    std::uint32_t m[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    static Big fromInt(int v) {
        Big r;
        if (v < 0) {
            r.neg = true;
            v = -v;
        }
        // magnitude = v << 200
        r.m[6] = static_cast<std::uint32_t>(v) << 8;
        r.m[7] = static_cast<std::uint32_t>(v) >> 24;
        return r;
    }
    static Big zero() { return Big{}; }
    bool isZero() const {
        for (int i = 0; i < 8; ++i) if (m[i] != 0) return false;
        return true;
    }
    void normalize() { if (isZero()) neg = false; }
};

int cmpMag(const Big& a, const Big& b) {
    for (int i = 7; i >= 0; --i) {
        if (a.m[i] != b.m[i]) return a.m[i] > b.m[i] ? 1 : -1;
    }
    return 0;
}

Big addMag(const Big& a, const Big& b) {
    Big r;
    std::uint64_t carry = 0;
    for (int i = 0; i < 8; ++i) {
        std::uint64_t s = static_cast<std::uint64_t>(a.m[i]) + b.m[i] + carry;
        r.m[i] = static_cast<std::uint32_t>(s & 0xFFFFFFFFULL);
        carry = s >> 32;
    }
    return r;
}

// assume a >= b in magnitude
Big subMag(const Big& a, const Big& b) {
    Big r;
    std::int64_t borrow = 0;
    for (int i = 0; i < 8; ++i) {
        std::int64_t d = static_cast<std::int64_t>(a.m[i]) - static_cast<std::int64_t>(b.m[i]) - borrow;
        if (d < 0) {
            d += (std::int64_t)1 << 32;
            borrow = 1;
        } else {
            borrow = 0;
        }
        r.m[i] = static_cast<std::uint32_t>(d);
    }
    return r;
}

Big add(const Big& a, const Big& b) {
    if (a.isZero()) return b;
    if (b.isZero()) return a;
    if (a.neg == b.neg) {
        Big r = addMag(a, b);
        r.neg = a.neg;
        r.normalize();
        return r;
    }
    int c = cmpMag(a, b);
    if (c == 0) return Big::zero();
    if (c > 0) {
        Big r = subMag(a, b);
        r.neg = a.neg;
        r.normalize();
        return r;
    }
    Big r = subMag(b, a);
    r.neg = b.neg;
    r.normalize();
    return r;
}

Big sub(const Big& a, const Big& b) {
    Big nb = b;
    if (!nb.isZero()) nb.neg = !nb.neg;
    return add(a, nb);
}

Big mul(const Big& a, const Big& b) {
    if (a.isZero() || b.isZero()) return Big::zero();
    std::uint32_t p[16] = {0};
    for (int i = 0; i < 8; ++i) {
        std::uint64_t carry = 0;
        for (int j = 0; j < 8; ++j) {
            std::uint64_t cur = static_cast<std::uint64_t>(p[i + j]) +
                                static_cast<std::uint64_t>(a.m[i]) * b.m[j] + carry;
            p[i + j] = static_cast<std::uint32_t>(cur & 0xFFFFFFFFULL);
            carry = cur >> 32;
        }
        p[i + 8] = static_cast<std::uint32_t>(carry);
    }
    // shift right by 200 bits: drop 6 limbs plus 8 bits
    Big r;
    for (int i = 0; i < 8; ++i) {
        r.m[i] = static_cast<std::uint32_t>((p[i + 6] >> 8) |
                                            (static_cast<std::uint32_t>(p[i + 7]) << 24));
    }
    r.neg = (a.neg != b.neg);
    r.normalize();
    return r;
}

Big divideBy2(const Big& a) {
    Big r;
    for (int i = 0; i < 8; ++i) {
        std::uint32_t lowBit = (i + 1 < 8) ? (a.m[i + 1] & 1u) : 0u;
        r.m[i] = (a.m[i] >> 1) | (lowBit << 31);
    }
    r.neg = a.neg;
    r.normalize();
    return r;
}

int signOf(const Big& a) {
    if (a.isZero()) return 0;
    return a.neg ? -1 : 1;
}

long double toLongDouble(const Big& a) {
    long double v = 0.0L;
    for (int i = 0; i < 8; ++i) {
        v += static_cast<long double>(a.m[i]) * std::ldexp(1.0L, 32 * i - 200);
    }
    return a.neg ? -v : v;
}

std::string decimal30(const Big& a) {
    // a is assumed >= 0. Truncation is far below the required tolerance.
    std::uint32_t intPart = a.m[6] >> 8; // bits 200 and above, low part
    // Actually integer part = floor(magnitude / 2^200): limbs 6 high 24 bits + limb 7
    std::uint64_t ip = (static_cast<std::uint64_t>(a.m[7]) << 24) |
                       (static_cast<std::uint64_t>(a.m[6] >> 8));
    // remainder = magnitude mod 2^200 (low 200 bits)
    std::uint32_t rem[7]; // 7 limbs = 224 bits, low 200 used
    for (int i = 0; i < 7; ++i) rem[i] = a.m[i];
    rem[6] &= 0x00FFFFFFu; // keep low 24 bits of limb 6
    // q = floor(rem * 10^30 / 2^200). 10^30 < 2^100.
    // Compute rem * 10^30 as big integer (up to ~300 bits, 10 limbs).
    std::uint32_t ten30[4] = {0x40000000u, 0x4674edeau, 0x9f2c9cd0u, 0x0000000cu};
    // Verify: 10^30 = 1000000000000000000000000000000
    // Use generic multiplication of rem (7 limbs) by a 4-limb constant.
    std::uint32_t prod[11] = {0};
    for (int i = 0; i < 7; ++i) {
        std::uint64_t carry = 0;
        for (int j = 0; j < 4; ++j) {
            std::uint64_t cur = static_cast<std::uint64_t>(prod[i + j]) +
                                static_cast<std::uint64_t>(rem[i]) * ten30[j] + carry;
            prod[i + j] = static_cast<std::uint32_t>(cur & 0xFFFFFFFFULL);
            carry = cur >> 32;
        }
        prod[i + 4] = static_cast<std::uint32_t>(carry);
    }
    // shift right by 200 bits: drop 6 limbs plus 8 bits
    std::uint32_t q[4] = {0, 0, 0, 0};
    for (int i = 0; i < 4; ++i) {
        q[i] = static_cast<std::uint32_t>((prod[i + 6] >> 8) |
                                          (static_cast<std::uint32_t>(prod[i + 7]) << 24));
    }
    std::string frac;
    frac.resize(30, '0');
    // q < 10^30, convert limb by limb from most significant.
    // Divide q by powers of 10^9 using 64-bit arithmetic on the 4 limbs.
    std::uint32_t qq[4] = {q[0], q[1], q[2], q[3]};
    std::string digits;
    for (int k = 0; k < 4; ++k) {
        // extract one group of 9 decimal digits (last group may be 30-27=3 digits)
        std::uint64_t remd = 0;
        std::uint32_t newq[4] = {0, 0, 0, 0};
        for (int i = 3; i >= 0; --i) {
            std::uint64_t cur = (remd << 32) | qq[i];
            newq[i] = static_cast<std::uint32_t>(cur / 1000000000ULL);
            remd = cur % 1000000000ULL;
        }
        // remd is the group, but we need groups in reverse order; store and reverse later
        std::string grp = std::to_string(remd);
        if (k < 3) {
            while (grp.size() < 9) grp = "0" + grp;
        }
        digits = grp + digits;
        for (int i = 0; i < 4; ++i) qq[i] = newq[i];
    }
    // digits should be 30 characters; pad/truncate defensively
    if (digits.size() < 30) digits = std::string(30 - digits.size(), '0') + digits;
    if (digits.size() > 30) digits = digits.substr(digits.size() - 30);
    (void)intPart;
    return std::to_string(ip) + "." + digits;
}

Big orbit(const Big& a, int steps) {
    Big x = Big::zero();
    Big one = Big::fromInt(1);
    for (int i = 0; i < steps; ++i) {
        Big x2 = mul(x, x);
        Big x4 = mul(x2, x2);
        x = sub(one, mul(a, x4));
    }
    return x;
}

// threshold 2^-110 in fixed-point magnitude: 1 << 90
Big widthThreshold() {
    Big t;
    t.m[2] = std::uint32_t(1) << 26; // bit 90
    return t;
}

bool absLessThan(const Big& a, const Big& thr) {
    Big aa = a;
    aa.neg = false;
    return cmpMag(aa, thr) < 0;
}

// threshold 1e-12 approx: magnitude 2^160 (bit 160)
Big halfThreshold() {
    Big t;
    t.m[5] = 1; // bit 160
    return t;
}

Big findRoot(int n, const Big& prev, const Big& step) {
    int steps = 1 << n;
    int halfSteps = 1 << (n - 1);
    Big cur = add(prev, step);
    int curSign = signOf(orbit(cur, steps));
    Big lo = cur;
    while (true) {
        Big next = add(cur, step);
        int nextSign = signOf(orbit(next, steps));
        if (nextSign != 0 && curSign != 0 && nextSign != curSign) {
            // bisect between lo (=cur) and next
            Big blo = lo;
            Big bhi = next;
            int bloSign = curSign;
            Big thr = widthThreshold();
            while (!absLessThan(sub(bhi, blo), thr)) {
                Big half = divideBy2(add(blo, bhi));
                int midSign = signOf(orbit(half, steps));
                if (midSign == 0) {
                    blo = half;
                    bhi = half;
                    break;
                }
                if (midSign == bloSign) {
                    blo = half;
                    bloSign = midSign;
                } else {
                    bhi = half;
                }
            }
            Big rhalf = divideBy2(add(blo, bhi));
            Big halfVal = orbit(rhalf, halfSteps);
            if (!absLessThan(halfVal, halfThreshold())) {
                return rhalf;
            }
            // Lower-period root: continue scanning from bhi.
            cur = bhi;
            curSign = signOf(orbit(cur, steps));
            lo = cur;
        } else {
            cur = next;
            curSign = nextSign;
            lo = cur;
            if (curSign == 0) {
                // Exact hit on a grid point (unlikely); treat as sign change next step.
                curSign = 1; // placeholder; next comparison will use new sign
                // To avoid missing, keep curSign as 0 handled by next iteration check:
                // reset by recomputing with a tiny offset is unnecessary; set to previous sign.
                // We simply continue; the next nextSign comparison requires both nonzero,
                // so this grid point will be skipped, acceptable.
            }
        }
    }
}

int main() {
    std::vector<Big> a;
    a.push_back(Big::fromInt(1)); // a(1)
    for (int n = 2; n <= 10; ++n) {
        Big step;
        if (n == 2) {
            step = Big::fromInt(1);
            // step = 0.01: construct directly
            Big s;
            // 0.01 * 2^200 = 2^200 / 100; use long double-free construction:
            // magnitude for 0.01: floor(2^200 / 100)
            // 2^200 = 16069370343396293744812291037882967155411220834097270469936071614510186741? too long.
            // Instead: step = 1/100 via repeated: use Big from integer 1 then divide by 100 by binary method.
            // Simpler: use decimal construction below.
            s = Big::zero();
            // Compute floor(2^200 / 100) limb-wise: 2^200 has bit 200 set.
            // Represent 2^200 as limbs: limb6 bit 8.
            std::uint32_t num[8] = {0, 0, 0, 0, 0, 0, std::uint32_t(1) << 8, 0};
            std::uint64_t rem = 0;
            std::uint32_t q[8] = {0};
            for (int i = 7; i >= 0; --i) {
                std::uint64_t cur = (rem << 32) | num[i];
                q[i] = static_cast<std::uint32_t>(cur / 100ULL);
                rem = cur % 100ULL;
            }
            for (int i = 0; i < 8; ++i) s.m[i] = q[i];
            step = s;
        } else {
            Big diff = sub(a[n - 2], a[n - 3]); // a(n-1) - a(n-2), positive
            // step = diff / 20 : divide magnitude by 20
            std::uint64_t rem = 0;
            Big s;
            for (int i = 7; i >= 0; --i) {
                std::uint64_t cur = (rem << 32) | diff.m[i];
                s.m[i] = static_cast<std::uint32_t>(cur / 20ULL);
                rem = cur % 20ULL;
            }
            s.neg = false;
            step = s;
        }
        a.push_back(findRoot(n, a[n - 2], step));
    }

    std::vector<long double> avals;
    for (const Big& v : a) avals.push_back(toLongDouble(v));

    std::vector<long double> deltas(a.size(), 0.0L);
    for (int n = 3; n <= 10; ++n) {
        // n here is 1-based index in a vector (a[n-1] is a(n))
        deltas[n - 1] = (avals[n - 2] - avals[n - 3]) / (avals[n - 1] - avals[n - 2]);
    }

    {
        std::ofstream out("steps.csv");
        out << "n,a,delta\n";
        out << std::fixed << std::setprecision(30);
        for (int n = 1; n <= 10; ++n) {
            out << n << ',' << decimal30(a[n - 1]) << ',';
            if (n <= 2) {
                out << "0\n";
            } else {
                out << std::setprecision(15) << deltas[n - 1] << '\n';
                out << std::setprecision(30);
            }
        }
    }

    // Extrapolation of limits.
    long double d8 = deltas[7];
    long double d9 = deltas[8];
    long double d10 = deltas[9];
    long double q = (d10 - d9) / (d9 - d8);
    long double deltaLimit = d10 + (d10 - d9) * q / (1.0L - q);
    long double diff10 = avals[9] - avals[8];
    long double limitA = avals[9] + diff10 / (deltaLimit - 1.0L);

    {
        std::ofstream out("results.json");
        out << std::fixed << std::setprecision(10);
        out << "{\"delta\": " << deltaLimit << ", \"limit\": ";
        out << std::setprecision(15) << limitA << "}\n";
    }
    return 0;
}
