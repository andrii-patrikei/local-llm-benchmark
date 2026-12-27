#include <cstdint>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

// Fixed-point arithmetic: value = integer / 2^248, integer is a signed
// 256-bit two's-complement number stored in 4 uint64_t limbs.
// 248 bits is far more than the ~171 bits needed to resolve the grid
// spacing 3e-52; the extra ~77 bits absorb the ~1e24 amplification
// that occurs each time the orbit passes near the repelling fixed point.

struct FP {
    uint64_t w[4];
};

static bool fp_negative(const FP &a) {
    return (a.w[3] >> 63) != 0;
}

// Negate a 4-limb two's-complement (or magnitude) array in place.
static void negate4(uint64_t out[4], const uint64_t in[4]) {
    unsigned __int128 carry = 1;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 s = (unsigned __int128)(~in[i]) + carry;
        out[i] = (uint64_t)s;
        carry = s >> 64;
    }
}

static FP fp_add(const FP &a, const FP &b) {
    FP r;
    unsigned __int128 carry = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 s = (unsigned __int128)a.w[i] + b.w[i] + carry;
        r.w[i] = (uint64_t)s;
        carry = s >> 64;
    }
    return r;
}

static FP fp_sub(const FP &a, const FP &b) {
    FP neg;
    negate4(neg.w, b.w);
    return fp_add(a, neg);
}

static FP fp_double(const FP &a) {
    FP r;
    unsigned __int128 carry = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 s = (unsigned __int128)a.w[i] * 2 + carry;
        r.w[i] = (uint64_t)s;
        carry = s >> 64;
    }
    return r;
}

// Unsigned magnitude multiplication: a,b are 4 limbs, res is 8 limbs.
static void multiply_mag(const uint64_t a[4], const uint64_t b[4],
                        uint64_t res[8]) {
    for (int i = 0; i < 8; ++i) res[i] = 0;
    for (int i = 0; i < 4; ++i) {
        if (a[i] == 0) continue;
        unsigned __int128 carry = 0;
        for (int j = 0; j < 4; ++j) {
            unsigned __int128 cur =
                (unsigned __int128)a[i] * b[j] + res[i + j] + carry;
            res[i + j] = (uint64_t)cur;
            carry = cur >> 64;
        }
        int k = i + 4;
        while (carry != 0 && k < 8) {
            unsigned __int128 cur = (unsigned __int128)res[k] + carry;
            res[k] = (uint64_t)cur;
            carry = cur >> 64;
            ++k;
        }
    }
}

// (a * b) >> 248, signed.
static FP fp_mul_shift(const FP &a, const FP &b) {
    uint64_t am[4];
    uint64_t bm[4];
    bool na = fp_negative(a);
    bool nb = fp_negative(b);
    if (na) negate4(am, a.w); else for (int i = 0; i < 4; ++i) am[i] = a.w[i];
    if (nb) negate4(bm, b.w); else for (int i = 0; i < 4; ++i) bm[i] = b.w[i];
    uint64_t res[8];
    multiply_mag(am, bm, res);
    // Shift right by 248 = 3 words + 56 bits.
    uint64_t r[4];
    for (int t = 0; t < 4; ++t) {
        uint64_t low = res[t + 3] >> 56;
        uint64_t high = (t + 4 < 8) ? (res[t + 4] << 8) : 0;
        r[t] = low | high;
    }
    FP out;
    if (na ^ nb) {
        negate4(out.w, r);
    } else {
        for (int i = 0; i < 4; ++i) out.w[i] = r[i];
    }
    return out;
}

static double fp_approx(const FP &a) {
    // Uses the top two limbs only; error < 2^-184, far below the
    // 1e-9 margin used for the escape test.
    double hi = std::ldexp((double)(int64_t)a.w[3], -56);
    double lo = std::ldexp((double)a.w[2], -120);
    return hi + lo;
}

// Exact test |z|^2 > 4, i.e. X^2+Y^2 > 2^498 (X,Y are scaled integers).
static bool exact_escape(const FP &x, const FP &y) {
    uint64_t xm[4];
    uint64_t ym[4];
    if (fp_negative(x)) negate4(xm, x.w); else for (int i = 0; i < 4; ++i) xm[i] = x.w[i];
    if (fp_negative(y)) negate4(ym, y.w); else for (int i = 0; i < 4; ++i) ym[i] = y.w[i];
    uint64_t rx[8];
    uint64_t ry[8];
    multiply_mag(xm, xm, rx);
    multiply_mag(ym, ym, ry);
    uint64_t sum[8];
    unsigned __int128 carry = 0;
    for (int i = 0; i < 8; ++i) {
        unsigned __int128 s = (unsigned __int128)rx[i] + ry[i] + carry;
        sum[i] = (uint64_t)s;
        carry = s >> 64;
    }
    // Threshold 2^498: limb 7, bit 50.
    for (int i = 7; i > 0; --i) {
        uint64_t thr = (i == 7) ? (uint64_t(1) << 50) : 0;
        if (sum[i] != thr) return sum[i] > thr;
    }
    return sum[0] > 0;
}

static uint16_t escape_count(const FP &cx, const FP &cy) {
    FP zr{ {0, 0, 0, 0} };
    FP zi{ {0, 0, 0, 0} };
    for (int step = 1; step <= 5000; ++step) {
        FP x2 = fp_mul_shift(zr, zr);
        FP y2 = fp_mul_shift(zi, zi);
        FP xy = fp_mul_shift(zr, zi);
        FP nx = fp_add(fp_sub(x2, y2), cx);
        FP ny = fp_add(fp_double(xy), cy);
        zr = nx;
        zi = ny;
        double ax = fp_approx(zr);
        double ay = fp_approx(zi);
        double mag2 = ax * ax + ay * ay;
        if (mag2 > 4.0 + 1e-9) return (uint16_t)step;
        if (mag2 < 4.0 - 1e-9) continue;
        if (exact_escape(zr, zi)) return (uint16_t)step;
    }
    return 0;
}

// ---- Big integer (unsigned, 4 limbs) for parsing the decimal centre ----

static void big_mul_small(uint64_t w[4], uint64_t m) {
    unsigned __int128 carry = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 s = (unsigned __int128)w[i] * m + carry;
        w[i] = (uint64_t)s;
        carry = s >> 64;
    }
}

static void big_add_small(uint64_t w[4], uint64_t v) {
    unsigned __int128 carry = v;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 s = (unsigned __int128)w[i] + carry;
        w[i] = (uint64_t)s;
        carry = s >> 64;
    }
}

static void big_sub_small(uint64_t w[4], uint64_t v) {
    // Assumes w >= v.
    uint64_t borrow = v;
    for (int i = 0; i < 4; ++i) {
        if (borrow == 0) break;
        if (w[i] >= borrow) {
            w[i] -= borrow;
            borrow = 0;
        } else {
            w[i] = (uint64_t)((unsigned __int128)w[i] + ((unsigned __int128)1 << 64) - borrow);
            borrow = 1;
        }
    }
}

// Parse a decimal string into (sign, magnitude) with magnitude = value*10^60.
static void parse_decimal(const std::string &s, bool &sign,
                         uint64_t mag[4]) {
    sign = false;
    for (int i = 0; i < 4; ++i) mag[i] = 0;
    std::size_t pos = 0;
    if (pos < s.size() && s[pos] == '-') {
        sign = true;
        ++pos;
    } else if (pos < s.size() && s[pos] == '+') {
        ++pos;
    }
    int frac_digits = 0;
    bool in_frac = false;
    std::string digits;
    for (; pos < s.size(); ++pos) {
        char c = s[pos];
        if (c == '.') {
            in_frac = true;
        } else if (c >= '0' && c <= '9') {
            digits.push_back(c);
            if (in_frac) ++frac_digits;
        }
    }
    while (frac_digits < 60) {
        digits.push_back('0');
        ++frac_digits;
    }
    // If more than 60 fractional digits were given, truncate them.
    // (The input specifies exactly 60.)
    std::size_t total = digits.size();
    for (std::size_t i = 0; i < total; ++i) {
        big_mul_small(mag, 10);
        big_add_small(mag, (uint64_t)(digits[i] - '0'));
    }
}

// Convert (sign, magnitude*10^60) to fixed point with scale 2^248.
static FP convert_to_fp(bool sign, const uint64_t mag[4]) {
    uint64_t r[8];
    for (int i = 0; i < 8; ++i) r[i] = 0;
    // Shift left by 248 = 3 words + 56 bits.
    r[3] = mag[0] << 56;
    r[4] = (mag[1] << 56) | (mag[0] >> 8);
    r[5] = (mag[2] << 56) | (mag[1] >> 8);
    r[6] = (mag[3] << 56) | (mag[2] >> 8);
    r[7] = mag[3] >> 8;
    for (int iter = 0; iter < 60; ++iter) {
        unsigned __int128 rem = 0;
        for (int i = 7; i >= 0; --i) {
            unsigned __int128 cur = (rem << 64) | (unsigned __int128)r[i];
            r[i] = (uint64_t)(cur / 10);
            rem = cur % 10;
        }
    }
    FP out;
    if (sign) {
        uint64_t tmp[4];
        for (int i = 0; i < 4; ++i) tmp[i] = r[i];
        negate4(out.w, tmp);
    } else {
        for (int i = 0; i < 4; ++i) out.w[i] = r[i];
    }
    return out;
}

int main() {
    std::ifstream in("centre.txt");
    if (!in) return 1;
    std::string vx;
    std::string vy;
    std::string t;
    std::string v;
    while (in >> t >> v) {
        if (t == "x") vx = v;
        else if (t == "y") vy = v;
    }

    bool sx;
    bool sy;
    uint64_t mx[4];
    uint64_t my[4];
    parse_decimal(vx, sx, mx);
    parse_decimal(vy, sy, my);

    // One step s = 3e-52 corresponds to 300000000 units of 10^-60.
    const uint64_t step_units = 300000000ULL;

    std::vector<FP> cx(240);
    std::vector<FP> cy(160);
    for (int j = 0; j < 240; ++j) {
        int k = j - 120;
        uint64_t mag[4];
        for (int i = 0; i < 4; ++i) mag[i] = mx[i];
        bool sign = sx;
        if (k > 0) {
            uint64_t amount = (uint64_t)k * step_units;
            if (sign) big_sub_small(mag, amount); else big_add_small(mag, amount);
        } else if (k < 0) {
            uint64_t amount = (uint64_t)(-k) * step_units;
            if (sign) big_add_small(mag, amount); else big_sub_small(mag, amount);
        }
        cx[(std::size_t)j] = convert_to_fp(sign, mag);
    }
    for (int i = 0; i < 160; ++i) {
        int k = 80 - i;
        uint64_t mag[4];
        for (int t2 = 0; t2 < 4; ++t2) mag[t2] = my[t2];
        bool sign = sy;
        if (k > 0) {
            uint64_t amount = (uint64_t)k * step_units;
            if (sign) big_sub_small(mag, amount); else big_add_small(mag, amount);
        } else if (k < 0) {
            uint64_t amount = (uint64_t)(-k) * step_units;
            if (sign) big_add_small(mag, amount); else big_sub_small(mag, amount);
        }
        cy[(std::size_t)i] = convert_to_fp(sign, mag);
    }

    std::vector<uint16_t> counts((std::size_t)160 * 240);
#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < 160; ++i) {
        for (int j = 0; j < 240; ++j) {
            counts[(std::size_t)i * 240 + (std::size_t)j] =
                escape_count(cx[(std::size_t)j], cy[(std::size_t)i]);
        }
    }

    std::ofstream out("counts.bin", std::ios::binary);
    if (!out) return 1;
    for (std::size_t idx = 0; idx < counts.size(); ++idx) {
        uint16_t v = counts[idx];
        char b0 = (char)(v & 0xFF);
        char b1 = (char)((v >> 8) & 0xFF);
        out.write(&b0, 1);
        out.write(&b1, 1);
    }
    out.close();

    long long inside = 0;
    long long smallest = 0;
    unsigned long long total = 0;
    for (std::size_t idx = 0; idx < counts.size(); ++idx) {
        unsigned int v = counts[idx];
        total += v;
        if (v == 0) ++inside;
        else if (smallest == 0 || (long long)v < smallest) smallest = (long long)v;
    }
    std::ofstream js("results.json");
    if (!js) return 1;
    js << "{\"inside\": " << inside << ", \"smallest\": " << smallest
       << ", \"total\": " << total << "}\n";
    return 0;
}
