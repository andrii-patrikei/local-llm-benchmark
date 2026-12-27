#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

constexpr int NLIMBS = 11;
constexpr int P = 640;
constexpr int WORD_SHIFT = P / 64;
constexpr int PROD_LIMBS = 2 * NLIMBS;
constexpr int MAXV_LIMBS = 24;

struct Fixed {
    uint64_t w[NLIMBS];
};

bool is_negative(const Fixed& a) {
    return (a.w[NLIMBS - 1] >> 63) != 0;
}

Fixed neg_fixed(const Fixed& a) {
    Fixed r{};
    uint64_t carry = 1;
    for (int i = 0; i < NLIMBS; ++i) {
        unsigned __int128 s = (unsigned __int128)(~a.w[i]) + carry;
        r.w[i] = (uint64_t)s;
        carry = (uint64_t)(s >> 64);
    }
    return r;
}

Fixed abs_fixed(const Fixed& a) {
    if (is_negative(a)) {
        return neg_fixed(a);
    }
    return a;
}

Fixed add_fixed(const Fixed& a, const Fixed& b) {
    Fixed r{};
    uint64_t carry = 0;
    for (int i = 0; i < NLIMBS; ++i) {
        unsigned __int128 s = (unsigned __int128)a.w[i] + b.w[i] + carry;
        r.w[i] = (uint64_t)s;
        carry = (uint64_t)(s >> 64);
    }
    return r;
}

Fixed sub_fixed(const Fixed& a, const Fixed& b) {
    return add_fixed(a, neg_fixed(b));
}

void mul_unsigned(const uint64_t* a, const uint64_t* b, uint64_t* prod) {
    for (int i = 0; i < PROD_LIMBS; ++i) {
        prod[i] = 0;
    }
    for (int i = 0; i < NLIMBS; ++i) {
        if (a[i] == 0) {
            continue;
        }
        uint64_t carry = 0;
        for (int j = 0; j < NLIMBS; ++j) {
            unsigned __int128 cur = (unsigned __int128)a[i] * b[j] + prod[i + j] + carry;
            prod[i + j] = (uint64_t)cur;
            carry = (uint64_t)(cur >> 64);
        }
        prod[i + NLIMBS] = carry;
    }
}

Fixed mul_shift(const Fixed& a, const Fixed& b) {
    Fixed ma = abs_fixed(a);
    Fixed mb = abs_fixed(b);
    uint64_t prod[PROD_LIMBS];
    mul_unsigned(ma.w, mb.w, prod);
    Fixed r{};
    for (int i = 0; i < NLIMBS; ++i) {
        r.w[i] = prod[WORD_SHIFT + i];
    }
    if (is_negative(a) != is_negative(b)) {
        r = neg_fixed(r);
    }
    return r;
}

bool le_threshold(const Fixed& a) {
    Fixed m = abs_fixed(a);
    // Threshold 1.25 * 2^P: bits P and P-2 set.
    for (int i = NLIMBS - 1; i >= 0; --i) {
        uint64_t thr = 0;
        if (i == WORD_SHIFT - 1) {
            thr = (uint64_t)1 << 62;
        } else if (i == WORD_SHIFT) {
            thr = 1;
        }
        if (m.w[i] < thr) {
            return true;
        }
        if (m.w[i] > thr) {
            return false;
        }
    }
    return true;
}

bool escapes(const Fixed& x, const Fixed& y) {
    Fixed ax = abs_fixed(x);
    Fixed ay = abs_fixed(y);
    uint64_t px[PROD_LIMBS];
    uint64_t py[PROD_LIMBS];
    mul_unsigned(ax.w, ax.w, px);
    mul_unsigned(ay.w, ay.w, py);
    uint64_t s[PROD_LIMBS];
    uint64_t carry = 0;
    for (int i = 0; i < PROD_LIMBS; ++i) {
        unsigned __int128 cur = (unsigned __int128)px[i] + py[i] + carry;
        s[i] = (uint64_t)cur;
        carry = (uint64_t)(cur >> 64);
    }
    // Threshold 2^(2P+2).
    const int thr_limb = (2 * P + 2) / 64;
    const int thr_bit = (2 * P + 2) % 64;
    for (int i = PROD_LIMBS - 1; i >= 0; --i) {
        uint64_t thr = 0;
        if (i == thr_limb) {
            thr = (uint64_t)1 << thr_bit;
        }
        if (s[i] > thr) {
            return true;
        }
        if (s[i] < thr) {
            return false;
        }
    }
    return false;
}

Fixed mul_small(const Fixed& a, int k) {
    if (k == 0) {
        Fixed r{};
        return r;
    }
    Fixed m = abs_fixed(a);
    uint64_t mag = (uint64_t)(k < 0 ? -k : k);
    Fixed r{};
    uint64_t carry = 0;
    for (int i = 0; i < NLIMBS; ++i) {
        unsigned __int128 cur = (unsigned __int128)m.w[i] * mag + carry;
        r.w[i] = (uint64_t)cur;
        carry = (uint64_t)(cur >> 64);
    }
    if (is_negative(a) != (k < 0)) {
        r = neg_fixed(r);
    }
    return r;
}

// Convert D * 2^P / 10^exp to a Fixed (positive magnitude, then sign).
Fixed from_scaled(const uint64_t* d, int d_len, int exp, bool negative) {
    uint64_t v[MAXV_LIMBS]{};
    for (int i = 0; i < d_len; ++i) {
        v[WORD_SHIFT + i] = d[i];
    }
    for (int e = 0; e < exp; ++e) {
        uint64_t rem = 0;
        for (int i = MAXV_LIMBS - 1; i >= 0; --i) {
            unsigned __int128 cur = ((unsigned __int128)rem << 64) | v[i];
            v[i] = (uint64_t)(cur / 10);
            rem = (uint64_t)(cur % 10);
        }
    }
    Fixed r{};
    for (int i = 0; i < NLIMBS; ++i) {
        r.w[i] = v[i];
    }
    if (negative) {
        r = neg_fixed(r);
    }
    return r;
}

Fixed decimal_string_to_fixed(const std::string& s) {
    bool negative = false;
    std::size_t pos = 0;
    if (pos < s.size() && s[pos] == '-') {
        negative = true;
        ++pos;
    } else if (pos < s.size() && s[pos] == '+') {
        ++pos;
    }
    std::size_t dot = s.find('.', pos);
    std::string int_part = (dot == std::string::npos) ? s.substr(pos) : s.substr(pos, dot - pos);
    std::string frac_part = (dot == std::string::npos) ? std::string() : s.substr(dot + 1);
    int exp = (int)frac_part.size();
    uint64_t d[10]{};
    std::string digits = int_part + frac_part;
    for (char ch : digits) {
        if (ch < '0' || ch > '9') {
            continue;
        }
        uint64_t carry = (uint64_t)(ch - '0');
        for (int i = 0; i < 10; ++i) {
            unsigned __int128 cur = (unsigned __int128)d[i] * 10 + carry;
            d[i] = (uint64_t)cur;
            carry = (uint64_t)(cur >> 64);
        }
    }
    return from_scaled(d, 10, exp, negative);
}

Fixed scaled_int_to_fixed(uint64_t dval, int exp) {
    uint64_t d[1] = {dval};
    return from_scaled(d, 1, exp, false);
}

int main() {
    std::ifstream in("centre.txt");
    if (!in) {
        return 1;
    }
    std::string key;
    std::string val;
    std::string xs;
    std::string ys;
    while (in >> key >> val) {
        if (key == "x") {
            xs = val;
        } else if (key == "y") {
            ys = val;
        }
    }
    Fixed centre_x = decimal_string_to_fixed(xs);
    Fixed centre_y = decimal_string_to_fixed(ys);
    Fixed step = scaled_int_to_fixed(3, 52);

    std::vector<Fixed> cx_by_col(240);
    std::vector<Fixed> cy_by_row(160);
    for (int j = 0; j < 240; ++j) {
        cx_by_col[j] = add_fixed(centre_x, mul_small(step, j - 120));
    }
    for (int i = 0; i < 160; ++i) {
        cy_by_row[i] = add_fixed(centre_y, mul_small(step, 80 - i));
    }

    std::vector<uint16_t> counts(240 * 160, 0);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < 160; ++i) {
        for (int j = 0; j < 240; ++j) {
            Fixed cx = cx_by_col[j];
            Fixed cy = cy_by_row[i];
            Fixed zx{};
            Fixed zy{};
            uint16_t cnt = 0;
            for (int step_idx = 1; step_idx <= 5000; ++step_idx) {
                Fixed x2 = mul_shift(zx, zx);
                Fixed y2 = mul_shift(zy, zy);
                Fixed xy = mul_shift(zx, zy);
                Fixed nx = add_fixed(sub_fixed(x2, y2), cx);
                Fixed ny = add_fixed(add_fixed(xy, xy), cy);
                zx = nx;
                zy = ny;
                if (!le_threshold(nx) || !le_threshold(ny)) {
                    if (escapes(nx, ny)) {
                        cnt = (uint16_t)step_idx;
                        break;
                    }
                }
            }
            counts[(std::size_t)i * 240 + (std::size_t)j] = cnt;
        }
    }

    {
        std::ofstream out("counts.bin", std::ios::binary);
        if (!out) {
            return 1;
        }
        std::vector<char> buf(counts.size() * 2);
        for (std::size_t k = 0; k < counts.size(); ++k) {
            buf[2 * k] = (char)(counts[k] & 0xFF);
            buf[2 * k + 1] = (char)((counts[k] >> 8) & 0xFF);
        }
        out.write(buf.data(), (std::streamsize)buf.size());
    }

    long long inside = 0;
    long long smallest = 0;
    bool have_smallest = false;
    long long total = 0;
    for (uint16_t c : counts) {
        total += c;
        if (c == 0) {
            ++inside;
        } else if (!have_smallest || c < (uint16_t)smallest) {
            smallest = c;
            have_smallest = true;
        }
    }
    if (!have_smallest) {
        smallest = 0;
    }
    {
        std::ofstream out("results.json");
        if (!out) {
            return 1;
        }
        out << "{\"inside\": " << inside << ", \"smallest\": " << smallest
            << ", \"total\": " << total << "}\n";
    }
    return 0;
}
