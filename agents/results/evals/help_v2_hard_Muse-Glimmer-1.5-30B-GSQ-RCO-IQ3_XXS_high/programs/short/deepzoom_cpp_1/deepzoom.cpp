#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

constexpr int LIMBS = 5;
constexpr int FRAC_BITS = 317;
constexpr int WORD_SHIFT = LIMBS - 1;
constexpr int BIT_SHIFT = 61;

struct Fixed {
    std::uint64_t w[LIMBS];
};

inline void neg_fixed(const Fixed& a, Fixed& out) {
    std::uint64_t carry = 1;
    for (int i = 0; i < LIMBS; ++i) {
        std::uint64_t inv = ~a.w[i];
        std::uint64_t sum = inv + carry;
        carry = (sum < inv) ? 1 : 0;
        out.w[i] = sum;
    }
}

inline void add_fixed(const Fixed& a, const Fixed& b, Fixed& out) {
    std::uint64_t carry = 0;
    for (int i = 0; i < LIMBS; ++i) {
        __int128 sum = static_cast<__int128>(a.w[i]) + static_cast<__int128>(b.w[i]) + carry;
        out.w[i] = static_cast<std::uint64_t>(sum);
        carry = static_cast<std::uint64_t>(sum >> 64);
    }
}

inline void sub_fixed(const Fixed& a, const Fixed& b, Fixed& out) {
    Fixed nb;
    neg_fixed(b, nb);
    add_fixed(a, nb, out);
}

inline void product_unsigned(const Fixed& a, const Fixed& b, std::uint64_t prod[2 * LIMBS]) {
    bool neg_a = (a.w[LIMBS - 1] >> 63) != 0;
    bool neg_b = (b.w[LIMBS - 1] >> 63) != 0;
    std::uint64_t mag_a[LIMBS];
    std::uint64_t mag_b[LIMBS];
    if (neg_a) {
        Fixed tmp;
        neg_fixed(a, tmp);
        for (int i = 0; i < LIMBS; ++i) mag_a[i] = tmp.w[i];
    } else {
        for (int i = 0; i < LIMBS; ++i) mag_a[i] = a.w[i];
    }
    if (neg_b) {
        Fixed tmp;
        neg_fixed(b, tmp);
        for (int i = 0; i < LIMBS; ++i) mag_b[i] = tmp.w[i];
    } else {
        for (int i = 0; i < LIMBS; ++i) mag_b[i] = b.w[i];
    }
    for (int i = 0; i < 2 * LIMBS; ++i) prod[i] = 0;
    for (int i = 0; i < LIMBS; ++i) {
        for (int j = 0; j < LIMBS; ++j) {
            __int128 p = static_cast<__int128>(mag_a[i]) * static_cast<__int128>(mag_b[j]);
            int k = i + j;
            __int128 sum = static_cast<__int128>(prod[k]) + static_cast<std::uint64_t>(p);
            prod[k] = static_cast<std::uint64_t>(sum);
            std::uint64_t carry = static_cast<std::uint64_t>(sum >> 64) + static_cast<std::uint64_t>(p >> 64);
            int t = k + 1;
            while (carry != 0 && t < 2 * LIMBS) {
                __int128 s2 = static_cast<__int128>(prod[t]) + carry;
                prod[t] = static_cast<std::uint64_t>(s2);
                carry = static_cast<std::uint64_t>(s2 >> 64);
                ++t;
            }
        }
    }
    if (neg_a != neg_b) {
        std::uint64_t carry = 1;
        for (int i = 0; i < 2 * LIMBS; ++i) {
            std::uint64_t inv = ~prod[i];
            std::uint64_t sum = inv + carry;
            carry = (sum < inv) ? 1 : 0;
            prod[i] = sum;
        }
    }
}

inline void mul_fixed(const Fixed& a, const Fixed& b, Fixed& out) {
    std::uint64_t prod[2 * LIMBS];
    product_unsigned(a, b, prod);
    // Round to nearest: add 2^(FRAC_BITS-1) before shifting right by FRAC_BITS.
    int limb_idx = (FRAC_BITS - 1) / 64;
    int bit_idx = (FRAC_BITS - 1) % 64;
    std::uint64_t carry = 1ULL << bit_idx;
    int t = limb_idx;
    while (carry != 0 && t < 2 * LIMBS) {
        std::uint64_t old = prod[t];
        prod[t] = old + carry;
        carry = (prod[t] < old) ? 1 : 0;
        ++t;
    }
    for (int k = 0; k < LIMBS; ++k) {
        std::uint64_t low = prod[k + WORD_SHIFT] >> BIT_SHIFT;
        std::uint64_t high = prod[k + WORD_SHIFT + 1] << (64 - BIT_SHIFT);
        out.w[k] = low | high;
    }
}

inline void shl1_fixed(const Fixed& a, Fixed& out) {
    std::uint64_t carry = 0;
    for (int i = 0; i < LIMBS; ++i) {
        std::uint64_t new_carry = a.w[i] >> 63;
        out.w[i] = (a.w[i] << 1) | carry;
        carry = new_carry;
    }
}

inline double approx_double(const Fixed& a) {
    return static_cast<double>(static_cast<std::int64_t>(a.w[LIMBS - 1])) / 2305843009213693952.0;
}

inline bool escaped_exact(const Fixed& x, const Fixed& y) {
    std::uint64_t px[2 * LIMBS];
    std::uint64_t py[2 * LIMBS];
    product_unsigned(x, x, px);
    product_unsigned(y, y, py);
    std::uint64_t sum[2 * LIMBS];
    std::uint64_t carry = 0;
    for (int i = 0; i < 2 * LIMBS; ++i) {
        __int128 s = static_cast<__int128>(px[i]) + static_cast<__int128>(py[i]) + carry;
        sum[i] = static_cast<std::uint64_t>(s);
        carry = static_cast<std::uint64_t>(s >> 64);
    }
    // Threshold 4 * 2^(2*FRAC_BITS) = 2^(2+2*FRAC_BITS).
    int thresh_limb = (2 + 2 * FRAC_BITS) / 64;
    int thresh_bit = (2 + 2 * FRAC_BITS) % 64;
    for (int i = 2 * LIMBS - 1; i >= 0; --i) {
        std::uint64_t thresh = (i == thresh_limb) ? (1ULL << thresh_bit) : 0ULL;
        if (sum[i] > thresh) return true;
        if (sum[i] < thresh) return false;
    }
    return false;
}

// a is assumed to be a non-negative fixed value (used for s).
inline void mul_small_fixed(const Fixed& a, int k, Fixed& out) {
    if (k == 0) {
        for (int i = 0; i < LIMBS; ++i) out.w[i] = 0;
        return;
    }
    bool neg = k < 0;
    std::uint64_t ak = neg ? static_cast<std::uint64_t>(-k) : static_cast<std::uint64_t>(k);
    std::uint64_t carry = 0;
    for (int i = 0; i < LIMBS; ++i) {
        __int128 prod = static_cast<__int128>(a.w[i]) * static_cast<__int128>(ak) + carry;
        out.w[i] = static_cast<std::uint64_t>(prod);
        carry = static_cast<std::uint64_t>(prod >> 64);
    }
    if (neg) {
        Fixed negated;
        neg_fixed(out, negated);
        out = negated;
    }
}

Fixed decimal_to_fixed(const std::string& str) {
    bool negative = false;
    std::string s = str;
    if (!s.empty() && s[0] == '-') {
        negative = true;
        s = s.substr(1);
    } else if (!s.empty() && s[0] == '+') {
        s = s.substr(1);
    }
    std::size_t dot = s.find('.');
    std::string intpart = (dot == std::string::npos) ? s : s.substr(0, dot);
    std::string fracpart = (dot == std::string::npos) ? std::string() : s.substr(dot + 1);
    std::string digits = intpart + fracpart;

    const int BIG_LIMBS = 16;
    std::uint64_t big[BIG_LIMBS] = {};
    for (char ch : digits) {
        if (ch < '0' || ch > '9') continue;
        std::uint64_t carry = static_cast<std::uint64_t>(ch - '0');
        for (int i = 0; i < BIG_LIMBS; ++i) {
            __int128 cur = static_cast<__int128>(big[i]) * 10 + carry;
            big[i] = static_cast<std::uint64_t>(cur);
            carry = static_cast<std::uint64_t>(cur >> 64);
        }
    }
    std::uint64_t shifted[BIG_LIMBS] = {};
    int ws = FRAC_BITS / 64;
    int bs = FRAC_BITS % 64;
    for (int i = 0; i < BIG_LIMBS; ++i) {
        if (i + ws < BIG_LIMBS) {
            shifted[i + ws] |= big[i] << bs;
        }
        if (bs != 0 && i + ws + 1 < BIG_LIMBS) {
            shifted[i + ws + 1] |= big[i] >> (64 - bs);
        }
    }
    std::vector<std::uint64_t> remainders;
    for (std::size_t iter = 0; iter < fracpart.size(); ++iter) {
        std::uint64_t rem = 0;
        for (int i = BIG_LIMBS - 1; i >= 0; --i) {
            __int128 cur = (static_cast<__int128>(rem) << 64) | static_cast<__int128>(shifted[i]);
            shifted[i] = static_cast<std::uint64_t>(cur / 10);
            rem = static_cast<std::uint64_t>(cur % 10);
        }
        remainders.push_back(rem);
    }
    bool round_up = false;
    if (!remainders.empty() && remainders.back() >= 5) {
        round_up = true;
    }
    if (round_up) {
        std::uint64_t carry = 1;
        for (int i = 0; i < BIG_LIMBS && carry != 0; ++i) {
            std::uint64_t old = shifted[i];
            shifted[i] = old + carry;
            carry = (shifted[i] < old) ? 1 : 0;
        }
    }
    Fixed result;
    for (int i = 0; i < LIMBS; ++i) result.w[i] = shifted[i];
    if (negative) {
        Fixed negated;
        neg_fixed(result, negated);
        result = negated;
    }
    return result;
}

inline std::uint16_t count_for(const Fixed& cx, const Fixed& cy) {
    Fixed zx;
    Fixed zy;
    for (int i = 0; i < LIMBS; ++i) {
        zx.w[i] = 0;
        zy.w[i] = 0;
    }
    for (int step = 1; step <= 5000; ++step) {
        Fixed xsq;
        Fixed ysq;
        Fixed xy;
        mul_fixed(zx, zx, xsq);
        mul_fixed(zy, zy, ysq);
        mul_fixed(zx, zy, xy);
        Fixed nx;
        Fixed ny;
        sub_fixed(xsq, ysq, nx);
        add_fixed(nx, cx, nx);
        shl1_fixed(xy, ny);
        add_fixed(ny, cy, ny);
        zx = nx;
        zy = ny;
        double xd = approx_double(zx);
        double yd = approx_double(zy);
        double mag2 = xd * xd + yd * yd;
        if (mag2 > 4.000000000001) return static_cast<std::uint16_t>(step);
        if (mag2 < 3.999999999999) continue;
        if (escaped_exact(zx, zy)) return static_cast<std::uint16_t>(step);
    }
    return 0;
}

int main() {
    std::ifstream in("centre.txt");
    if (!in) return 1;
    std::string label_x;
    std::string value_x;
    std::string label_y;
    std::string value_y;
    if (!(in >> label_x >> value_x >> label_y >> value_y)) return 1;

    Fixed centre_x = decimal_to_fixed(value_x);
    Fixed centre_y = decimal_to_fixed(value_y);
    std::string s_str = "0.";
    s_str += std::string(51, '0');
    s_str += '3';
    Fixed s_fixed = decimal_to_fixed(s_str);

    constexpr int COLS = 240;
    constexpr int ROWS = 160;
    std::vector<std::uint16_t> counts(static_cast<std::size_t>(COLS) * static_cast<std::size_t>(ROWS));

#pragma omp parallel for schedule(static)
    for (int idx = 0; idx < COLS * ROWS; ++idx) {
        int i = idx / COLS;
        int j = idx % COLS;
        int dx = j - 120;
        int dy = 80 - i;
        Fixed offset_x;
        Fixed offset_y;
        mul_small_fixed(s_fixed, dx, offset_x);
        mul_small_fixed(s_fixed, dy, offset_y);
        Fixed cx;
        Fixed cy;
        add_fixed(centre_x, offset_x, cx);
        add_fixed(centre_y, offset_y, cy);
        counts[static_cast<std::size_t>(idx)] = count_for(cx, cy);
    }

    long long inside = 0;
    long long smallest = 0;
    bool have_smallest = false;
    long long total = 0;
    for (std::uint16_t c : counts) {
        total += c;
        if (c == 0) {
            ++inside;
        } else if (!have_smallest || c < smallest) {
            smallest = c;
            have_smallest = true;
        }
    }
    if (!have_smallest) smallest = 0;

    {
        std::ofstream out("counts.bin", std::ios::binary);
        if (!out) return 1;
        std::vector<unsigned char> buffer(counts.size() * 2);
        for (std::size_t idx = 0; idx < counts.size(); ++idx) {
            buffer[2 * idx] = static_cast<unsigned char>(counts[idx] & 0xFF);
            buffer[2 * idx + 1] = static_cast<unsigned char>((counts[idx] >> 8) & 0xFF);
        }
        out.write(reinterpret_cast<const char*>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
    }
    {
        std::ofstream out("results.json");
        if (!out) return 1;
        out << "{\"inside\": " << inside << ", \"smallest\": " << smallest << ", \"total\": " << total << "}\n";
    }
    return 0;
}
