#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct Fixed {
    uint64_t w[4];
};

static const int P = 252;

static bool is_negative(const Fixed &a) {
    return (a.w[3] >> 63) != 0;
}

static Fixed zero_fixed() {
    Fixed r;
    r.w[0] = 0;
    r.w[1] = 0;
    r.w[2] = 0;
    r.w[3] = 0;
    return r;
}

static Fixed neg_fixed(const Fixed &a) {
    Fixed r;
    uint64_t carry = 1;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 s = (unsigned __int128)(~a.w[i]) + carry;
        r.w[i] = (uint64_t)s;
        carry = (uint64_t)(s >> 64);
    }
    return r;
}

static Fixed add_fixed(const Fixed &a, const Fixed &b) {
    Fixed r;
    uint64_t carry = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 s = (unsigned __int128)a.w[i] + b.w[i] + carry;
        r.w[i] = (uint64_t)s;
        carry = (uint64_t)(s >> 64);
    }
    return r;
}

static Fixed sub_fixed(const Fixed &a, const Fixed &b) {
    Fixed r;
    int borrow = 0;
    for (int i = 0; i < 4; ++i) {
        __int128 d = (__int128)a.w[i] - (__int128)b.w[i] - borrow;
        r.w[i] = (uint64_t)d;
        borrow = (d < 0) ? 1 : 0;
    }
    return r;
}

static Fixed abs_fixed(const Fixed &a) {
    if (is_negative(a)) return neg_fixed(a);
    return a;
}

// Unsigned helpers operating on raw limbs.
static void mul_small_unsigned(uint64_t w[4], uint64_t k) {
    unsigned __int128 carry = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 cur = (unsigned __int128)w[i] * k + carry;
        w[i] = (uint64_t)cur;
        carry = cur >> 64;
    }
}

static void add_small_unsigned(uint64_t w[4], uint64_t k) {
    unsigned __int128 carry = k;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 cur = (unsigned __int128)w[i] + carry;
        w[i] = (uint64_t)cur;
        carry = cur >> 64;
        if (carry == 0) break;
    }
}

static void add_unsigned(uint64_t dst[4], const uint64_t src[4]) {
    uint64_t carry = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 cur = (unsigned __int128)dst[i] + src[i] + carry;
        dst[i] = (uint64_t)cur;
        carry = (uint64_t)(cur >> 64);
    }
}

static void div_small_unsigned(uint64_t w[4], uint64_t d) {
    uint64_t rem = 0;
    for (int i = 3; i >= 0; --i) {
        unsigned __int128 cur = ((unsigned __int128)rem << 64) | w[i];
        // rem < d <= 10, so cur fits.
        // Actually rem*2^64 + w[i] as unsigned __int128 is fine.
        w[i] = (uint64_t)(cur / d);
        rem = (uint64_t)(cur % d);
    }
}

static Fixed parse_decimal(const std::string &s) {
    size_t pos = 0;
    bool neg = false;
    if (pos < s.size() && s[pos] == '-') {
        neg = true;
        ++pos;
    }
    Fixed mag = zero_fixed();
    while (pos < s.size() && s[pos] != '.') {
        mul_small_unsigned(mag.w, 10);
        add_small_unsigned(mag.w, (uint64_t)(s[pos] - '0'));
        ++pos;
    }
    // Scale integer part by 2^P.
    {
        uint64_t shifted[4] = {0, 0, 0, 0};
        int word_shift = P / 64;
        int bit_shift = P % 64;
        for (int i = 3; i >= 0; --i) {
            uint64_t v = 0;
            if (i >= word_shift) {
                v |= mag.w[i - word_shift] << bit_shift;
                if (i - word_shift - 1 >= 0 && bit_shift != 0) {
                    v |= mag.w[i - word_shift - 1] >> (64 - bit_shift);
                }
            }
            shifted[i] = v;
        }
        mag.w[0] = shifted[0];
        mag.w[1] = shifted[1];
        mag.w[2] = shifted[2];
        mag.w[3] = shifted[3];
    }
    if (pos < s.size() && s[pos] == '.') {
        ++pos;
        uint64_t t[4] = {0, 0, 0, (1ULL << 60)}; // 2^P
        while (pos < s.size()) {
            div_small_unsigned(t, 10);
            uint64_t digit = (uint64_t)(s[pos] - '0');
            if (digit != 0) {
                uint64_t term[4] = {t[0], t[1], t[2], t[3]};
                mul_small_unsigned(term, digit);
                add_unsigned(mag.w, term);
            }
            ++pos;
        }
    }
    if (neg) return neg_fixed(mag);
    return mag;
}

static Fixed mul_small_signed(const Fixed &a, int k) {
    if (k == 0) return zero_fixed();
    Fixed ma = abs_fixed(a);
    uint64_t magv = (k < 0) ? (uint64_t)(-k) : (uint64_t)k;
    mul_small_unsigned(ma.w, magv);
    bool neg = (k < 0) != is_negative(a);
    if (neg) return neg_fixed(ma);
    return ma;
}

// (a * b) >> shift, truncated toward zero, as signed Fixed.
static Fixed mul_shifted(const Fixed &a, const Fixed &b, int shift) {
    Fixed ma = abs_fixed(a);
    Fixed mb = abs_fixed(b);
    uint64_t prod[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < 4; ++j) {
            unsigned __int128 cur = (unsigned __int128)ma.w[i] * mb.w[j] + prod[i + j] + carry;
            prod[i + j] = (uint64_t)cur;
            carry = cur >> 64;
        }
        int k = i + 4;
        unsigned __int128 s = (unsigned __int128)prod[k] + carry;
        prod[k] = (uint64_t)s;
        uint64_t carry2 = (uint64_t)(s >> 64);
        while (carry2 != 0 && k < 7) {
            ++k;
            unsigned __int128 ss = (unsigned __int128)prod[k] + carry2;
            prod[k] = (uint64_t)ss;
            carry2 = (uint64_t)(ss >> 64);
        }
    }
    Fixed res;
    int word_shift = shift / 64;
    int bit_shift = shift % 64;
    for (int k = 0; k < 4; ++k) {
        uint64_t low = prod[k + word_shift] >> bit_shift;
        uint64_t high = 0;
        if (bit_shift != 0 && k + word_shift + 1 < 8) {
            high = prod[k + word_shift + 1] << (64 - bit_shift);
        }
        res.w[k] = low | high;
    }
    if (is_negative(a) != is_negative(b)) {
        res = neg_fixed(res);
    }
    return res;
}

static bool magnitude_le(const Fixed &a, const Fixed &b) {
    // Compare unsigned magnitudes (a,b already absolute values).
    for (int i = 3; i >= 0; --i) {
        if (a.w[i] < b.w[i]) return true;
        if (a.w[i] > b.w[i]) return false;
    }
    return true;
}

static bool magnitude_gt(const Fixed &a, const Fixed &b) {
    for (int i = 3; i >= 0; --i) {
        if (a.w[i] > b.w[i]) return true;
        if (a.w[i] < b.w[i]) return false;
    }
    return false;
}

static bool is_escape(const Fixed &x, const Fixed &y, const Fixed &thr14,
                      const Fixed &thr2) {
    Fixed mx = abs_fixed(x);
    Fixed my = abs_fixed(y);
    if (magnitude_gt(mx, thr2) || magnitude_gt(my, thr2)) return true;
    if (magnitude_le(mx, thr14) && magnitude_le(my, thr14)) return false;
    // Exact check: |x|^2 + |y|^2 > 4 ?
    // Compute full products of magnitudes and compare sum to 2^(2P+2).
    // Use mul_shifted with shift 0 would lose? Instead compute product array directly.
    auto full_square = [](const Fixed &v, uint64_t prod[8]) {
        Fixed m = abs_fixed(v);
        for (int k = 0; k < 8; ++k) prod[k] = 0;
        for (int i = 0; i < 4; ++i) {
            unsigned __int128 carry = 0;
            for (int j = 0; j < 4; ++j) {
                unsigned __int128 cur = (unsigned __int128)m.w[i] * m.w[j] + prod[i + j] + carry;
                prod[i + j] = (uint64_t)cur;
                carry = cur >> 64;
            }
            int k = i + 4;
            unsigned __int128 s = (unsigned __int128)prod[k] + carry;
            prod[k] = (uint64_t)s;
            uint64_t carry2 = (uint64_t)(s >> 64);
            while (carry2 != 0 && k < 7) {
                ++k;
                unsigned __int128 ss = (unsigned __int128)prod[k] + carry2;
                prod[k] = (uint64_t)ss;
                carry2 = (uint64_t)(ss >> 64);
            }
        }
    };
    uint64_t px[8];
    uint64_t py[8];
    full_square(mx, px);
    full_square(my, py);
    // Sum px + py, compare to threshold bit 2P+2 = 506.
    uint64_t sum[8];
    uint64_t carry = 0;
    for (int i = 0; i < 8; ++i) {
        unsigned __int128 cur = (unsigned __int128)px[i] + py[i] + carry;
        sum[i] = (uint64_t)cur;
        carry = (uint64_t)(cur >> 64);
    }
    // Threshold: 1 << 506 => limb 7, bit 58.
    for (int i = 7; i >= 0; --i) {
        uint64_t thr = (i == 7) ? (1ULL << 58) : 0;
        if (sum[i] > thr) return true;
        if (sum[i] < thr) return false;
    }
    return false; // exactly 4: not > 2
}

static uint16_t escape_count(const Fixed &cx, const Fixed &cy, const Fixed &thr14,
                            const Fixed &thr2) {
    Fixed zx = zero_fixed();
    Fixed zy = zero_fixed();
    for (int n = 1; n <= 5000; ++n) {
        Fixed x2 = mul_shifted(zx, zx, P);
        Fixed y2 = mul_shifted(zy, zy, P);
        Fixed xy2 = mul_shifted(zx, zy, P - 1); // 2*zx*zy
        Fixed nx = add_fixed(sub_fixed(x2, y2), cx);
        Fixed ny = add_fixed(xy2, cy);
        if (is_escape(nx, ny, thr14, thr2)) return (uint16_t)n;
        zx = nx;
        zy = ny;
    }
    return 0;
}

int main() {
    std::ifstream in("centre.txt");
    if (!in) return 1;
    std::string k1, v1, k2, v2;
    if (!(in >> k1 >> v1 >> k2 >> v2)) return 1;
    Fixed cx0;
    Fixed cy0;
    if (k1 == "x" && k2 == "y") {
        cx0 = parse_decimal(v1);
        cy0 = parse_decimal(v2);
    } else if (k1 == "y" && k2 == "x") {
        cy0 = parse_decimal(v1);
        cx0 = parse_decimal(v2);
    } else {
        return 1;
    }
    // s = 3e-52
    std::string s_str = "0.";
    for (int i = 0; i < 51; ++i) s_str += '0';
    s_str += '3';
    Fixed delta = parse_decimal(s_str);

    const int COLS = 240;
    const int ROWS = 160;
    std::vector<Fixed> cx_col(COLS);
    std::vector<Fixed> cy_row(ROWS);
    for (int j = 0; j < COLS; ++j) {
        cx_col[j] = add_fixed(cx0, mul_small_signed(delta, j - 120));
    }
    for (int i = 0; i < ROWS; ++i) {
        cy_row[i] = add_fixed(cy0, mul_small_signed(delta, 80 - i));
    }
    // Thresholds.
    Fixed thr2;
    thr2.w[0] = 0;
    thr2.w[1] = 0;
    thr2.w[2] = 0;
    thr2.w[3] = (1ULL << 61); // 2^(P+1)
    Fixed thr14;
    thr14.w[0] = 0;
    thr14.w[1] = 0;
    thr14.w[2] = 0;
    thr14.w[3] = (1ULL << 60); // 2^P
    mul_small_unsigned(thr14.w, 14);
    div_small_unsigned(thr14.w, 10); // floor(1.4 * 2^P)

    std::vector<uint16_t> counts((size_t)ROWS * (size_t)COLS, 0);
#pragma omp parallel for schedule(static)
    for (int idx = 0; idx < ROWS * COLS; ++idx) {
        int i = idx / COLS;
        int j = idx % COLS;
        counts[idx] = escape_count(cx_col[j], cy_row[i], thr14, thr2);
    }
    long long inside = 0;
    long long smallest = 0;
    bool has_nonzero = false;
    long long total = 0;
    for (size_t idx = 0; idx < counts.size(); ++idx) {
        uint16_t c = counts[idx];
        total += c;
        if (c == 0) {
            ++inside;
        } else {
            if (!has_nonzero || c < smallest) smallest = c;
            has_nonzero = true;
        }
    }
    if (!has_nonzero) smallest = 0;
    std::ofstream bin("counts.bin", std::ios::binary);
    if (!bin) return 1;
    for (size_t idx = 0; idx < counts.size(); ++idx) {
        uint16_t c = counts[idx];
        uint8_t lo = (uint8_t)(c & 0xff);
        uint8_t hi = (uint8_t)((c >> 8) & 0xff);
        bin.put((char)lo);
        bin.put((char)hi);
    }
    bin.close();
    std::ofstream js("results.json");
    if (!js) return 1;
    js << "{\"inside\": " << inside << ", \"smallest\": " << smallest
       << ", \"total\": " << total << "}\n";
    return 0;
}
