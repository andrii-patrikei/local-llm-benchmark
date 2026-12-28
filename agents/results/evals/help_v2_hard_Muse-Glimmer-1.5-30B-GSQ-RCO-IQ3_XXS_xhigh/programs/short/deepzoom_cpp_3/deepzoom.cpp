#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <cmath>

namespace {

constexpr int LIMBS = 9;
constexpr int K = 512;
constexpr int SHIFT_LIMBS = 8; // K / 64

struct Fixed {
    uint64_t v[LIMBS];
};

struct Big16 {
    uint64_t v[16];
};

void add_fixed(const Fixed& a, const Fixed& b, Fixed& out) {
    uint64_t carry = 0;
    for (int i = 0; i < LIMBS; ++i) {
        unsigned __int128 s = (unsigned __int128)a.v[i] + (unsigned __int128)b.v[i] + (unsigned __int128)carry;
        out.v[i] = (uint64_t)s;
        carry = (uint64_t)(s >> 64);
    }
}

void neg_fixed(const Fixed& a, Fixed& out) {
    uint64_t carry = 1;
    for (int i = 0; i < LIMBS; ++i) {
        unsigned __int128 s = (unsigned __int128)(~a.v[i]) + (unsigned __int128)carry;
        out.v[i] = (uint64_t)s;
        carry = (uint64_t)(s >> 64);
    }
}

void sub_fixed(const Fixed& a, const Fixed& b, Fixed& out) {
    Fixed nb;
    neg_fixed(b, nb);
    add_fixed(a, nb, out);
}

void mul_shift(const Fixed& a, const Fixed& b, Fixed& out) {
    bool sign_a = (a.v[LIMBS - 1] >> 63) != 0;
    bool sign_b = (b.v[LIMBS - 1] >> 63) != 0;
    Fixed ma;
    Fixed mb;
    if (sign_a) neg_fixed(a, ma); else ma = a;
    if (sign_b) neg_fixed(b, mb); else mb = b;
    uint64_t prod[2 * LIMBS] = {};
    for (int i = 0; i < LIMBS; ++i) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < LIMBS; ++j) {
            unsigned __int128 t = (unsigned __int128)ma.v[i] * (unsigned __int128)mb.v[j] + (unsigned __int128)prod[i + j] + carry;
            prod[i + j] = (uint64_t)t;
            carry = t >> 64;
        }
        int k = i + LIMBS;
        while (carry != 0 && k < 2 * LIMBS) {
            unsigned __int128 t = (unsigned __int128)prod[k] + carry;
            prod[k] = (uint64_t)t;
            carry = t >> 64;
            ++k;
        }
    }
    // Add 2^(K-1) (half ulp) before the shift, for rounding to nearest magnitude.
    {
        unsigned __int128 t = (unsigned __int128)prod[SHIFT_LIMBS - 1] + (unsigned __int128)(1ULL << 63);
        prod[SHIFT_LIMBS - 1] = (uint64_t)t;
        uint64_t carry = (uint64_t)(t >> 64);
        int k = SHIFT_LIMBS;
        while (carry != 0 && k < 2 * LIMBS) {
            unsigned __int128 tt = (unsigned __int128)prod[k] + (unsigned __int128)carry;
            prod[k] = (uint64_t)tt;
            carry = (uint64_t)(tt >> 64);
            ++k;
        }
    }
    Fixed mag;
    for (int i = 0; i < LIMBS; ++i) {
        mag.v[i] = prod[i + SHIFT_LIMBS];
    }
    if (sign_a ^ sign_b) {
        neg_fixed(mag, out);
    } else {
        out = mag;
    }
}

double fixed_to_double_approx(const Fixed& a) {
    // Top 128 bits (limbs 7 and 8): T = S >> 448, so value = T / 2^64.
    __int128 t = (((__int128)(int64_t)a.v[8]) << 64) | (__int128)a.v[7];
    static const double scale = std::ldexp(1.0, -64);
    return (double)t * scale;
}

bool escape_exact(const Fixed& x, const Fixed& y) {
    Fixed xx;
    Fixed yy;
    Fixed sum;
    mul_shift(x, x, xx);
    mul_shift(y, y, yy);
    add_fixed(xx, yy, sum);
    // Threshold 4 * 2^K: limb 8 = 4, others 0. sum >= 0.
    for (int i = LIMBS - 1; i >= 0; --i) {
        uint64_t thr = (i == 8) ? 4ULL : 0ULL;
        if (sum.v[i] > thr) return true;
        if (sum.v[i] < thr) return false;
    }
    return false;
}

uint16_t escape_count(const Fixed& cx, const Fixed& cy) {
    Fixed zx;
    Fixed zy;
    for (int i = 0; i < LIMBS; ++i) {
        zx.v[i] = 0;
        zy.v[i] = 0;
    }
    for (int step = 1; step <= 5000; ++step) {
        Fixed xx;
        Fixed yy;
        Fixed xy;
        Fixed nzx;
        Fixed nzy;
        Fixed t1;
        Fixed two_xy;
        mul_shift(zx, zx, xx);
        mul_shift(zy, zy, yy);
        mul_shift(zx, zy, xy);
        sub_fixed(xx, yy, t1);
        add_fixed(t1, cx, nzx);
        {
            uint64_t carry = 0;
            for (int i = 0; i < LIMBS; ++i) {
                uint64_t new_carry = xy.v[i] >> 63;
                two_xy.v[i] = (xy.v[i] << 1) | carry;
                carry = new_carry;
            }
        }
        add_fixed(two_xy, cy, nzy);
        double ax = fixed_to_double_approx(nzx);
        double ay = fixed_to_double_approx(nzy);
        double sq = ax * ax + ay * ay;
        if (sq > 4.0 + 1e-9) return (uint16_t)step;
        if (sq < 4.0 - 1e-9) {
            zx = nzx;
            zy = nzy;
            continue;
        }
        if (escape_exact(nzx, nzy)) return (uint16_t)step;
        zx = nzx;
        zy = nzy;
    }
    return 0;
}

// --- Big16 helpers for parsing (only used once) ---

void zero_big(Big16& a) {
    for (int i = 0; i < 16; ++i) a.v[i] = 0;
}

void mul_small(Big16& a, uint64_t m) {
    unsigned __int128 carry = 0;
    for (int i = 0; i < 16; ++i) {
        unsigned __int128 t = (unsigned __int128)a.v[i] * (unsigned __int128)m + carry;
        a.v[i] = (uint64_t)t;
        carry = t >> 64;
    }
}

void add_small(Big16& a, uint64_t d) {
    unsigned __int128 carry = (unsigned __int128)d;
    for (int i = 0; i < 16 && carry != 0; ++i) {
        unsigned __int128 t = (unsigned __int128)a.v[i] + carry;
        a.v[i] = (uint64_t)t;
        carry = t >> 64;
    }
}

void shift_left_1(Big16& a) {
    uint64_t carry = 0;
    for (int i = 0; i < 16; ++i) {
        uint64_t new_carry = a.v[i] >> 63;
        a.v[i] = (a.v[i] << 1) | carry;
        carry = new_carry;
    }
}

int compare_big(const Big16& a, const Big16& b) {
    for (int i = 15; i >= 0; --i) {
        if (a.v[i] > b.v[i]) return 1;
        if (a.v[i] < b.v[i]) return -1;
    }
    return 0;
}

void subtract_big(Big16& a, const Big16& b) {
    uint64_t borrow = 0;
    for (int i = 0; i < 16; ++i) {
        unsigned __int128 av = (unsigned __int128)a.v[i];
        unsigned __int128 bv = (unsigned __int128)b.v[i] + (unsigned __int128)borrow;
        if (av >= bv) {
            a.v[i] = (uint64_t)(av - bv);
            borrow = 0;
        } else {
            a.v[i] = (uint64_t)((av + ((unsigned __int128)1 << 64) - bv));
            borrow = 1;
        }
    }
}

void add_one_big(Big16& a) {
    uint64_t carry = 1;
    for (int i = 0; i < 16 && carry != 0; ++i) {
        unsigned __int128 t = (unsigned __int128)a.v[i] + (unsigned __int128)carry;
        a.v[i] = (uint64_t)t;
        carry = (uint64_t)(t >> 64);
    }
}

bool get_bit(const Big16& a, int idx) {
    return (a.v[idx / 64] >> (idx % 64)) & 1ULL;
}

Big16 pow10_big(int exp) {
    Big16 d;
    zero_big(d);
    d.v[0] = 1;
    for (int i = 0; i < exp; ++i) mul_small(d, 10);
    return d;
}

Fixed divide_to_fixed(const Big16& numerator, const Big16& divisor, bool negative) {
    int hi = -1;
    for (int limb = 15; limb >= 0; --limb) {
        if (numerator.v[limb] != 0) {
            int bit = 63;
            while (bit > 0 && ((numerator.v[limb] >> bit) & 1ULL) == 0ULL) --bit;
            hi = limb * 64 + bit;
            break;
        }
    }
    Big16 remainder;
    Big16 quotient;
    zero_big(remainder);
    zero_big(quotient);
    if (hi >= 0) {
        for (int idx = hi; idx >= 0; --idx) {
            shift_left_1(remainder);
            if (get_bit(numerator, idx)) remainder.v[0] |= 1ULL;
            if (compare_big(remainder, divisor) >= 0) {
                subtract_big(remainder, divisor);
                quotient.v[idx / 64] |= (1ULL << (idx % 64));
            }
        }
        Big16 twice = remainder;
        shift_left_1(twice);
        if (compare_big(twice, divisor) >= 0) add_one_big(quotient);
    }
    Fixed out;
    if (!negative) {
        for (int i = 0; i < LIMBS; ++i) out.v[i] = quotient.v[i];
    } else {
        uint64_t carry = 1;
        for (int i = 0; i < LIMBS; ++i) {
            unsigned __int128 s = (unsigned __int128)(~quotient.v[i]) + (unsigned __int128)carry;
            out.v[i] = (uint64_t)s;
            carry = (uint64_t)(s >> 64);
        }
    }
    return out;
}

Fixed parse_decimal(const std::string& text) {
    bool negative = false;
    std::string s = text;
    if (!s.empty() && s[0] == '-') {
        negative = true;
        s = s.substr(1);
    }
    std::string int_part;
    std::string frac_part;
    std::string::size_type dot = s.find('.');
    if (dot == std::string::npos) {
        int_part = s;
    } else {
        int_part = s.substr(0, dot);
        frac_part = s.substr(dot + 1);
    }
    Big16 x;
    zero_big(x);
    for (char c : int_part) {
        if (c >= '0' && c <= '9') {
            mul_small(x, 10);
            add_small(x, (uint64_t)(c - '0'));
        }
    }
    for (char c : frac_part) {
        if (c >= '0' && c <= '9') {
            mul_small(x, 10);
            add_small(x, (uint64_t)(c - '0'));
        }
    }
    Big16 numerator;
    zero_big(numerator);
    for (int i = 0; i < 16 && i + SHIFT_LIMBS < 16; ++i) {
        numerator.v[i + SHIFT_LIMBS] = x.v[i];
    }
    Big16 divisor = pow10_big((int)frac_part.size());
    return divide_to_fixed(numerator, divisor, negative);
}

Fixed offset_fixed(int offset) {
    bool negative = offset < 0;
    uint64_t magnitude = (uint64_t)(negative ? -offset : offset) * 3ULL;
    Big16 numerator;
    zero_big(numerator);
    numerator.v[SHIFT_LIMBS] = magnitude;
    Big16 divisor = pow10_big(52);
    return divide_to_fixed(numerator, divisor, negative);
}

std::string trim(const std::string& s) {
    std::string::size_type first = 0;
    while (first < s.size() && (s[first] == ' ' || s[first] == '\t' || s[first] == '\r' || s[first] == '\n')) ++first;
    std::string::size_type last = s.size();
    while (last > first && (s[last - 1] == ' ' || s[last - 1] == '\t' || s[last - 1] == '\r' || s[last - 1] == '\n')) --last;
    return s.substr(first, last - first);
}

} // namespace

int main() {
    Fixed cx_centre;
    Fixed cy_centre;
    bool have_x = false;
    bool have_y = false;
    {
        std::ifstream in("centre.txt");
        std::string line;
        while (std::getline(in, line)) {
            std::string::size_type pos = line.find(' ');
            if (pos == std::string::npos) continue;
            std::string key = trim(line.substr(0, pos));
            std::string value = trim(line.substr(pos + 1));
            if (value.empty()) continue;
            if (key == "x") {
                cx_centre = parse_decimal(value);
                have_x = true;
            } else if (key == "y") {
                cy_centre = parse_decimal(value);
                have_y = true;
            }
        }
    }
    if (!have_x || !have_y) {
        std::cerr << "centre.txt missing x or y\n";
        return 1;
    }

    std::vector<Fixed> xoff(241);
    std::vector<Fixed> yoff(161);
    for (int idx = 0; idx < 241; ++idx) xoff[(std::size_t)idx] = offset_fixed(idx - 120);
    for (int idx = 0; idx < 161; ++idx) yoff[(std::size_t)idx] = offset_fixed(idx - 80);

    std::vector<Fixed> cx(240);
    std::vector<Fixed> cy(160);
    for (int j = 0; j < 240; ++j) add_fixed(cx_centre, xoff[(std::size_t)(j - 120 + 120)], cx[(std::size_t)j]);
    for (int i = 0; i < 160; ++i) add_fixed(cy_centre, yoff[(std::size_t)(80 - i + 80)], cy[(std::size_t)i]);

    std::vector<uint16_t> counts((std::size_t)160 * 240);

#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < 160; ++i) {
        for (int j = 0; j < 240; ++j) {
            counts[(std::size_t)i * 240 + (std::size_t)j] = escape_count(cx[(std::size_t)j], cy[(std::size_t)i]);
        }
    }

    {
        std::ofstream out("counts.bin", std::ios::binary);
        for (uint16_t c : counts) {
            char lo = (char)(c & 0xFF);
            char hi = (char)((c >> 8) & 0xFF);
            out.put(lo);
            out.put(hi);
        }
    }

    long long inside = 0;
    long long smallest = 0;
    long long total = 0;
    bool seen_nonzero = false;
    for (uint16_t c : counts) {
        total += (long long)c;
        if (c == 0) {
            ++inside;
        } else {
            if (!seen_nonzero || (long long)c < smallest) smallest = (long long)c;
            seen_nonzero = true;
        }
    }
    if (!seen_nonzero) smallest = 0;

    {
        std::ofstream out("results.json");
        out << "{\"inside\": " << inside << ", \"smallest\": " << smallest << ", \"total\": " << total << "}\n";
    }
    return 0;
}
