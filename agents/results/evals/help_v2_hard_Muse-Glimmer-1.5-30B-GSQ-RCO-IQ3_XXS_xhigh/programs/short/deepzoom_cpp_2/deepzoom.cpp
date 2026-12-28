#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

constexpr int F = 248;                 // fractional bits
constexpr int LIMBS = 4;              // 256-bit fixed point
constexpr int WORD_SHIFT = F / 64;    // 3
constexpr int BIT_SHIFT = F % 64;     // 56

struct Fixed {
    std::uint64_t w[LIMBS];
};

inline Fixed add_fixed(const Fixed &a, const Fixed &b) {
    Fixed r{};
    std::uint64_t carry = 0;
    for (int i = 0; i < LIMBS; ++i) {
        __uint128_t cur = (__uint128_t)a.w[i] + (__uint128_t)b.w[i] + (__uint128_t)carry;
        r.w[i] = (std::uint64_t)cur;
        carry = (std::uint64_t)(cur >> 64);
    }
    return r;
}

inline Fixed sub_fixed(const Fixed &a, const Fixed &b) {
    Fixed r{};
    std::uint64_t borrow = 0;
    for (int i = 0; i < LIMBS; ++i) {
        __uint128_t cur = (__uint128_t)a.w[i] + (__uint128_t)(~b.w[i]) + (__uint128_t)(1 - borrow);
        // cur = a - b - borrow computed via two's complement trick
        r.w[i] = (std::uint64_t)cur;
        borrow = (cur >> 64) == 0 ? 1 : 0;
        // Actually if cur overflowed (>=2^64), borrow=0 else borrow=1
        // The line above: cur>>64 ==0 means no overflow -> borrow next =1
        // This is correct.
    }
    return r;
}

// Multiply two 256-bit signed numbers, round to nearest,
// then shift right by F, giving a 256-bit signed result.
// Uses sign-magnitude: multiply absolute values, then apply sign.
inline bool is_negative_fixed(const Fixed &a) {
    return (a.w[LIMBS - 1] >> 63) != 0;
}
inline Fixed negate_fixed(const Fixed &a) {
    Fixed r{};
    std::uint64_t carry = 1;
    for (int i = 0; i < LIMBS; ++i) {
        __uint128_t cur = (__uint128_t)(~a.w[i]) + (__uint128_t)carry;
        r.w[i] = (std::uint64_t)cur;
        carry = (std::uint64_t)(cur >> 64);
    }
    return r;
}
inline Fixed mul_shift(const Fixed &a, const Fixed &b) {
    bool neg = is_negative_fixed(a) != is_negative_fixed(b);
    Fixed mag_a = is_negative_fixed(a) ? negate_fixed(a) : a;
    Fixed mag_b = is_negative_fixed(b) ? negate_fixed(b) : b;
    std::uint64_t p[2 * LIMBS] = {};
    for (int i = 0; i < LIMBS; ++i) {
        __uint128_t carry = 0;
        for (int j = 0; j < LIMBS; ++j) {
            __uint128_t cur = (__uint128_t)mag_a.w[i] * (__uint128_t)mag_b.w[j] + (__uint128_t)p[i + j] + carry;
            p[i + j] = (std::uint64_t)cur;
            carry = cur >> 64;
        }
        int k = i + LIMBS;
        while (carry != 0) {
            __uint128_t cur = (__uint128_t)p[k] + carry;
            p[k] = (std::uint64_t)cur;
            carry = cur >> 64;
            ++k;
        }
    }
    // Add rounding half-ulp: 1 << (F-1)
    {
        int wi = (F - 1) / 64;
        int bo = (F - 1) % 64;
        __uint128_t carry = (__uint128_t)(1ULL << bo);
        int k = wi;
        while (carry != 0) {
            __uint128_t cur = (__uint128_t)p[k] + carry;
            p[k] = (std::uint64_t)cur;
            carry = cur >> 64;
            ++k;
        }
    }
    Fixed r{};
    for (int k = 0; k < LIMBS; ++k) {
        std::uint64_t low = p[k + WORD_SHIFT] >> BIT_SHIFT;
        std::uint64_t high = p[k + WORD_SHIFT + 1] << (64 - BIT_SHIFT);
        r.w[k] = low | high;
    }
    if (neg) r = negate_fixed(r);
    return r;
}

// Unsigned square of the magnitude of a Fixed, as 8 limbs.
inline void square_abs(const Fixed &a, std::uint64_t out[2 * LIMBS]) {
    Fixed mag = is_negative_fixed(a) ? negate_fixed(a) : a;
    for (int i = 0; i < 2 * LIMBS; ++i) out[i] = 0;
    for (int i = 0; i < LIMBS; ++i) {
        __uint128_t carry = 0;
        for (int j = 0; j < LIMBS; ++j) {
            __uint128_t cur = (__uint128_t)mag.w[i] * (__uint128_t)mag.w[j] + (__uint128_t)out[i + j] + carry;
            out[i + j] = (std::uint64_t)cur;
            carry = cur >> 64;
        }
        int k = i + LIMBS;
        while (carry != 0) {
            __uint128_t cur = (__uint128_t)out[k] + carry;
            out[k] = (std::uint64_t)cur;
            carry = cur >> 64;
            ++k;
        }
    }
}

inline bool escape_exact(const Fixed &r, const Fixed &i) {
    std::uint64_t sr[2 * LIMBS];
    std::uint64_t si[2 * LIMBS];
    square_abs(r, sr);
    square_abs(i, si);
    std::uint64_t sum[2 * LIMBS];
    std::uint64_t carry = 0;
    for (int k = 0; k < 2 * LIMBS; ++k) {
        __uint128_t cur = (__uint128_t)sr[k] + (__uint128_t)si[k] + (__uint128_t)carry;
        sum[k] = (std::uint64_t)cur;
        carry = (std::uint64_t)(cur >> 64);
    }
    // Threshold is 4 * (2^F)^2 = 2^(2F+2)
    int exp_thr = 2 * F + 2;
    int thr_word = exp_thr / 64;
    int thr_bit = exp_thr % 64;
    for (int k = 2 * LIMBS - 1; k >= 0; --k) {
        std::uint64_t thr = (k == thr_word) ? (1ULL << thr_bit) : 0ULL;
        if (sum[k] != thr) {
            return sum[k] > thr;
        }
    }
    return false; // equal: not > 2
}

inline bool escape_check(const Fixed &r, const Fixed &i) {
    // Approximate using only the top limb: error < 2^-(F-192).
    double divisor = (double)(1ULL << (F - 192));
    double approx_r = (double)(std::int64_t)r.w[LIMBS - 1] / divisor;
    double approx_i = (double)(std::int64_t)i.w[LIMBS - 1] / divisor;
    double s = approx_r * approx_r + approx_i * approx_i;
    double margin = 16.0 / divisor;
    if (s > 4.0 + margin) return true;
    if (s < 4.0 - margin) return false;
    return escape_exact(r, i);
}

// ---------- Big-integer helpers for parsing decimals ----------
// Little-endian uint64 array, size BIG_LIMBS.
constexpr int BIG_LIMBS = 16;

inline void big_mul_small(std::uint64_t a[BIG_LIMBS], std::uint64_t m) {
    __uint128_t carry = 0;
    for (int i = 0; i < BIG_LIMBS; ++i) {
        __uint128_t cur = (__uint128_t)a[i] * (__uint128_t)m + carry;
        a[i] = (std::uint64_t)cur;
        carry = cur >> 64;
    }
}

inline void big_add_small(std::uint64_t a[BIG_LIMBS], std::uint64_t v) {
    __uint128_t carry = v;
    int i = 0;
    while (carry != 0) {
        __uint128_t cur = (__uint128_t)a[i] + carry;
        a[i] = (std::uint64_t)cur;
        carry = cur >> 64;
        ++i;
    }
}

inline void big_shift_left(std::uint64_t a[BIG_LIMBS], int shift) {
    int word_shift = shift / 64;
    int bit_shift = shift % 64;
    std::uint64_t tmp[BIG_LIMBS] = {};
    for (int i = BIG_LIMBS - 1; i >= 0; --i) {
        std::uint64_t low = (i >= word_shift) ? a[i - word_shift] : 0ULL;
        std::uint64_t high = 0ULL;
        if (bit_shift != 0 && i - word_shift - 1 >= 0) {
            high = a[i - word_shift - 1] >> (64 - bit_shift);
        }
        if (bit_shift != 0) {
            tmp[i] = (low << bit_shift) | high;
        } else {
            tmp[i] = low;
        }
    }
    for (int i = 0; i < BIG_LIMBS; ++i) a[i] = tmp[i];
}

// Divide big integer by 10, return remainder.
inline std::uint64_t big_div10(std::uint64_t a[BIG_LIMBS]) {
    std::uint64_t rem = 0;
    for (int i = BIG_LIMBS - 1; i >= 0; --i) {
        __uint128_t cur = (__uint128_t)rem * ((__uint128_t)1 << 64) + (__uint128_t)a[i];
        a[i] = (std::uint64_t)(cur / 10);
        rem = (std::uint64_t)(cur % 10);
    }
    return rem;
}

// Convert a decimal value D / 10^nf (D given as digit string) to Fixed
// (signed), rounding to nearest multiple of 2^-F.
inline Fixed decimal_to_fixed(const std::string &digits, int nf, bool negative) {
    std::uint64_t a[BIG_LIMBS] = {};
    for (char ch : digits) {
        if (ch >= '0' && ch <= '9') {
            big_mul_small(a, 10);
            big_add_small(a, (std::uint64_t)(ch - '0'));
        }
    }
    big_shift_left(a, F);
    // Divide by 10 nf times, collecting remainders.
    std::vector<std::uint64_t> rems;
    rems.reserve((std::size_t)nf);
    for (int t = 0; t < nf; ++t) {
        std::uint64_t r = big_div10(a);
        rems.push_back(r);
    }
    bool round_up = false;
    if (nf > 0) {
        std::uint64_t last = rems[(std::size_t)(nf - 1)];
        if (last > 5) {
            round_up = true;
        } else if (last == 5) {
            for (int t = 0; t < nf - 1; ++t) {
                if (rems[(std::size_t)t] != 0) {
                    round_up = true;
                    break;
                }
            }
            // Tie (all zero) : round up, error is half ulp either way.
            if (!round_up) round_up = true;
        }
    }
    if (round_up) {
        big_add_small(a, 1);
    }
    Fixed r{};
    for (int i = 0; i < LIMBS; ++i) r.w[i] = a[i];
    if (negative) r = negate_fixed(r);
    return r;
}

inline Fixed parse_decimal(const std::string &s) {
    bool negative = false;
    std::string t = s;
    std::size_t pos = 0;
    if (!t.empty() && t[0] == '-') {
        negative = true;
        pos = 1;
    }
    std::string digits;
    int nf = 0;
    bool in_frac = false;
    for (std::size_t i = pos; i < t.size(); ++i) {
        if (t[i] == '.') {
            in_frac = true;
        } else if (t[i] >= '0' && t[i] <= '9') {
            digits.push_back(t[i]);
            if (in_frac) ++nf;
        }
    }
    return decimal_to_fixed(digits, nf, negative);
}

inline Fixed fixed_mul_small(const Fixed &a, long long k) {
    if (k == 0) {
        Fixed r{};
        return r;
    }
    bool neg = k < 0;
    unsigned long long uk = neg ? (unsigned long long)(-k) : (unsigned long long)k;
    Fixed r{};
    __uint128_t carry = 0;
    for (int i = 0; i < LIMBS; ++i) {
        __uint128_t cur = (__uint128_t)a.w[i] * (__uint128_t)uk + carry;
        r.w[i] = (std::uint64_t)cur;
        carry = cur >> 64;
    }
    if (neg) r = negate_fixed(r);
    return r;
}

int main() {
    std::ifstream in("centre.txt");
    if (!in) {
        return 1;
    }
    std::string label1, xs, label2, ys;
    if (!(in >> label1 >> xs >> label2 >> ys)) {
        return 1;
    }
    Fixed cx0 = parse_decimal(xs);
    Fixed cy0 = parse_decimal(ys);
    // s = 3e-52 : D=3, nf=52
    Fixed s_fixed = decimal_to_fixed("3", 52, false);

    Fixed cx_arr[240];
    Fixed cy_arr[160];
    for (int j = 0; j < 240; ++j) {
        int k = j - 120;
        cx_arr[j] = add_fixed(cx0, fixed_mul_small(s_fixed, k));
    }
    for (int i = 0; i < 160; ++i) {
        int k = 80 - i;
        cy_arr[i] = add_fixed(cy0, fixed_mul_small(s_fixed, k));
    }

    std::vector<std::uint16_t> counts(240 * 160, 0);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < 160; ++i) {
        for (int j = 0; j < 240; ++j) {
            const Fixed &c = cx_arr[j];
            const Fixed &cc = cy_arr[i];
            Fixed zr{};
            Fixed zi{};
            std::uint16_t result = 0;
            for (int step = 1; step <= 5000; ++step) {
                Fixed rr = mul_shift(zr, zr);
                Fixed ii = mul_shift(zi, zi);
                Fixed ri = mul_shift(zr, zi);
                Fixed nzr = sub_fixed(rr, ii);
                nzr = add_fixed(nzr, c);
                Fixed nzi = add_fixed(ri, ri); // 2*ri
                nzi = add_fixed(nzi, cc);
                zr = nzr;
                zi = nzi;
                if (escape_check(zr, zi)) {
                    result = (std::uint16_t)step;
                    break;
                }
            }
            counts[(std::size_t)i * 240 + (std::size_t)j] = result;
        }
    }

    long long inside = 0;
    long long smallest = -1;
    long long total = 0;
    for (std::uint16_t v : counts) {
        total += (long long)v;
        if (v == 0) {
            ++inside;
        } else if (smallest < 0 || (long long)v < smallest) {
            smallest = (long long)v;
        }
    }
    if (smallest < 0) smallest = 0;

    std::ofstream bin("counts.bin", std::ios::binary);
    if (!bin) {
        return 1;
    }
    for (std::uint16_t v : counts) {
        std::uint8_t lo = (std::uint8_t)(v & 0xFFU);
        std::uint8_t hi = (std::uint8_t)((v >> 8) & 0xFFU);
        bin.put((char)lo);
        bin.put((char)hi);
    }
    bin.close();

    std::ofstream js("results.json");
    if (!js) {
        return 1;
    }
    js << "{\"inside\": " << inside << ", \"smallest\": " << smallest << ", \"total\": " << total << "}\n";
    js.close();
    return 0;
}
