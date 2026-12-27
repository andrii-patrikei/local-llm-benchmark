#include <cstdint>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <omp.h>

#ifndef DEEPZOOM_LIMBS
#define DEEPZOOM_LIMBS 6
#endif
constexpr int L = DEEPZOOM_LIMBS;
// Value = sign * mag / 2^SCALE_BITS. SCALE_BITS < L*64 leaves integer limbs.
constexpr int SCALE_LIMBS = L - 1;
constexpr int SCALE_BITS = SCALE_LIMBS * 64;

struct Fixed {
    int sign; // -1,0,1
    uint64_t m[L];
};

static void mag_add(const uint64_t* a, const uint64_t* b, uint64_t* out) {
    unsigned __int128 carry = 0;
    for (int i = 0; i < L; ++i) {
        unsigned __int128 s = (unsigned __int128)a[i] + b[i] + carry;
        out[i] = (uint64_t)s;
        carry = s >> 64;
    }
}
static int mag_cmp(const uint64_t* a, const uint64_t* b) {
    for (int i = L - 1; i >= 0; --i) {
        if (a[i] != b[i]) return a[i] > b[i] ? 1 : -1;
    }
    return 0;
}
static void mag_sub_safe(const uint64_t* a, const uint64_t* b, uint64_t* out) {
    uint64_t borrow = 0;
    for (int i = 0; i < L; ++i) {
        uint64_t bv = b[i] + borrow;
        uint64_t newborrow = (bv < b[i]) || (a[i] < bv) ? 1 : 0;
        // if bv overflowed, a[i] < bv is false (bv wrapped small) but overflow flag set
        out[i] = a[i] - bv;
        borrow = newborrow;
    }
}

static Fixed make_fixed(int sign, const uint64_t* mag) {
    Fixed f;
    f.sign = sign;
    for (int i = 0; i < L; ++i) f.m[i] = mag[i];
    bool zero = true;
    for (int i = 0; i < L; ++i) if (mag[i]) zero = false;
    if (zero) f.sign = 0;
    return f;
}
static Fixed add_fixed(const Fixed& a, const Fixed& b) {
    if (a.sign == 0) return b;
    if (b.sign == 0) return a;
    if (a.sign == b.sign) {
        uint64_t out[L];
        mag_add(a.m, b.m, out);
        return make_fixed(a.sign, out);
    }
    int c = mag_cmp(a.m, b.m);
    if (c == 0) {
        Fixed z; z.sign = 0; for (int i = 0; i < L; ++i) z.m[i] = 0; return z;
    } else if (c > 0) {
        uint64_t out[L];
        mag_sub_safe(a.m, b.m, out);
        return make_fixed(a.sign, out);
    } else {
        uint64_t out[L];
        mag_sub_safe(b.m, a.m, out);
        return make_fixed(b.sign, out);
    }
}

// Multiply magnitudes, produce full 2L limbs product.
static void mul_full(const uint64_t* a, const uint64_t* b, uint64_t* prod) {
    for (int i = 0; i < 2 * L; ++i) prod[i] = 0;
    for (int i = 0; i < L; ++i) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < L; ++j) {
            unsigned __int128 cur = (unsigned __int128)a[i] * b[j] + prod[i + j] + carry;
            prod[i + j] = (uint64_t)cur;
            carry = cur >> 64;
        }
        int k = i + L;
        while (carry) {
            unsigned __int128 cur = (unsigned __int128)prod[k] + carry;
            prod[k] = (uint64_t)cur;
            carry = cur >> 64;
            ++k;
        }
    }
}

// --- Big unsigned (vector) for parsing / conversion ---
static void big_mul10_add(std::vector<uint64_t>& v, uint64_t d) {
    unsigned __int128 carry = d;
    for (size_t i = 0; i < v.size(); ++i) {
        unsigned __int128 cur = (unsigned __int128)v[i] * 10 + carry;
        v[i] = (uint64_t)cur;
        carry = cur >> 64;
    }
    while (carry) {
        v.push_back((uint64_t)carry);
        carry >>= 64;
    }
    while (v.size() > 1 && v.back() == 0) v.pop_back();
}
static std::vector<uint64_t> parse_decimal_mag(const std::string& digits) {
    std::vector<uint64_t> v{0};
    for (char ch : digits) {
        if (ch >= '0' && ch <= '9') big_mul10_add(v, (uint64_t)(ch - '0'));
    }
    return v;
}
static std::vector<uint64_t> pow10_big(int k) {
    std::vector<uint64_t> v{1};
    for (int i = 0; i < k; ++i) big_mul10_add(v, 0);
    return v;
}
static void big_shl(std::vector<uint64_t>& v, int bits) {
    int limbs = bits / 64;
    int rem = bits % 64;
    if (rem) {
        uint64_t carry = 0;
        for (size_t i = 0; i < v.size(); ++i) {
            uint64_t newcarry = v[i] >> (64 - rem);
            v[i] = (v[i] << rem) | carry;
            carry = newcarry;
        }
        if (carry) v.push_back(carry);
    }
    if (limbs) v.insert(v.begin(), (size_t)limbs, 0);
    while (v.size() > 1 && v.back() == 0) v.pop_back();
}
static bool big_ge(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
    if (a.size() != b.size()) return a.size() > b.size();
    for (size_t i = a.size(); i-- > 0;) {
        if (a[i] != b[i]) return a[i] > b[i];
    }
    return true;
}
static void big_sub(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b, std::vector<uint64_t>& out) {
    out.assign(a.size(), 0);
    uint64_t borrow = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint64_t bv = (i < b.size() ? b[i] : 0) + borrow;
        bool ov = (bv < (i < b.size() ? b[i] : 0));
        bool under = a[i] < bv;
        out[i] = a[i] - bv;
        borrow = (ov || under) ? 1 : 0;
    }
    while (out.size() > 1 && out.back() == 0) out.pop_back();
}
static void big_inc(std::vector<uint64_t>& v) {
    unsigned __int128 carry = 1;
    for (size_t i = 0; i < v.size() && carry; ++i) {
        unsigned __int128 cur = (unsigned __int128)v[i] + carry;
        v[i] = (uint64_t)cur;
        carry = cur >> 64;
    }
    if (carry) v.push_back((uint64_t)carry);
}
// Divide numerator by denominator, rounding to nearest. Returns quotient vector.
static std::vector<uint64_t> big_div_round(std::vector<uint64_t> num, const std::vector<uint64_t>& den) {
    std::vector<uint64_t> quot;
    std::vector<uint64_t> rem{0};
    // total bits
    int total_bits = 0;
    for (int i = (int)num.size() - 1; i >= 0; --i) {
        if (num[i]) { total_bits = i * 64 + 64; break; }
    }
    if (total_bits == 0) return std::vector<uint64_t>{0};
    for (int bit = total_bits - 1; bit >= 0; --bit) {
        // rem = rem*2 + bit
        uint64_t bitval = (num[bit / 64] >> (bit % 64)) & 1ULL;
        uint64_t carry = bitval;
        for (size_t i = 0; i < rem.size(); ++i) {
            uint64_t newcarry = rem[i] >> 63;
            rem[i] = (rem[i] << 1) | carry;
            carry = newcarry;
        }
        if (carry) rem.push_back(carry);
        uint64_t qbit = 0;
        if (big_ge(rem, den)) {
            std::vector<uint64_t> tmp;
            big_sub(rem, den, tmp);
            rem = tmp;
            qbit = 1;
        }
        // append qbit at position bit
        int idx = bit / 64;
        int off = bit % 64;
        if ((int)quot.size() <= idx) quot.resize(idx + 1, 0);
        if (qbit) quot[idx] |= (1ULL << off);
    }
    while (quot.size() > 1 && quot.back() == 0) quot.pop_back();
    // rounding: if 2*rem >= den, increment
    std::vector<uint64_t> twice = rem;
    uint64_t carry = 0;
    for (size_t i = 0; i < twice.size(); ++i) {
        uint64_t nc = twice[i] >> 63;
        twice[i] = (twice[i] << 1) | carry;
        carry = nc;
    }
    if (carry) twice.push_back(carry);
    if (big_ge(twice, den)) big_inc(quot);
    return quot;
}
static Fixed from_big(const std::vector<uint64_t>& q, int sign) {
    uint64_t mag[L];
    for (int i = 0; i < L; ++i) mag[i] = (i < (int)q.size() ? q[i] : 0);
    return make_fixed(sign, mag);
}
static Fixed decimal_to_fixed(const std::string& s) {
    int sign = 1;
    std::string digits;
    for (char ch : s) {
        if (ch == '-') sign = -1;
        else if (ch >= '0' && ch <= '9') digits.push_back(ch);
    }
    // digits are integer+fraction; total fractional digits = count after '.'
    // Find '.' position in original
    size_t dot = s.find('.');
    int frac_digits = 0;
    if (dot != std::string::npos) {
        for (size_t i = dot + 1; i < s.size(); ++i) if (s[i] >= '0' && s[i] <= '9') ++frac_digits;
    }
    std::vector<uint64_t> num = parse_decimal_mag(digits);
    big_shl(num, SCALE_BITS);
    std::vector<uint64_t> den = pow10_big(frac_digits);
    std::vector<uint64_t> q = big_div_round(num, den);
    return from_big(q, sign);
}
static Fixed offset_to_fixed(int dx) {
    if (dx == 0) { Fixed z; z.sign = 0; for (int i = 0; i < L; ++i) z.m[i] = 0; return z; }
    int sign = dx > 0 ? 1 : -1;
    std::vector<uint64_t> num{ (uint64_t)(dx > 0 ? dx : -dx) * 3ULL };
    big_shl(num, SCALE_BITS);
    std::vector<uint64_t> den = pow10_big(52);
    std::vector<uint64_t> q = big_div_round(num, den);
    return from_big(q, sign);
}

int main() {
    std::ifstream in("centre.txt");
    if (!in) return 1;
    std::string line, xs, ys;
    while (std::getline(in, line)) {
        std::istringstream ss(line);
        std::string key, val;
        if (ss >> key >> val) {
            if (key == "x") xs = val;
            else if (key == "y") ys = val;
        }
    }
    Fixed cx0 = decimal_to_fixed(xs);
    Fixed cy0 = decimal_to_fixed(ys);
    Fixed offx[240];
    Fixed offy[160];
    for (int j = 0; j < 240; ++j) offx[j] = offset_to_fixed(j - 120);
    for (int i = 0; i < 160; ++i) offy[i] = offset_to_fixed(80 - i);

    std::vector<uint16_t> counts(240 * 160, 0);

    #pragma omp parallel
    {
        uint64_t prod[2 * L];
        uint64_t prod2[2 * L];
        uint64_t prod3[2 * L];
        uint64_t shifted[L];
        uint64_t shifted2[L];
        uint64_t shifted3[L];
        #pragma omp for schedule(static)
        for (int i = 0; i < 160; ++i) {
            for (int j = 0; j < 240; ++j) {
                Fixed cx = add_fixed(cx0, offx[j]);
                Fixed cy = add_fixed(cy0, offy[i]);
                Fixed zx; zx.sign = 0; for (int k = 0; k < L; ++k) zx.m[k] = 0;
                Fixed zy; zy.sign = 0; for (int k = 0; k < L; ++k) zy.m[k] = 0;
                uint16_t cnt = 0;
                for (int step = 1; step <= 5000; ++step) {
                    mul_full(zx.m, zx.m, prod);
                    mul_full(zy.m, zy.m, prod2);
                    mul_full(zx.m, zy.m, prod3);
                    // nx = zx^2 - zy^2 + cx  (shifted by SCALE_LIMBS limbs)
                    for (int k = 0; k < L; ++k) shifted[k] = prod[SCALE_LIMBS + k];
                    for (int k = 0; k < L; ++k) shifted2[k] = prod2[SCALE_LIMBS + k];
                    Fixed nx;
                    {
                        int cmp = mag_cmp(shifted, shifted2);
                        if (cmp == 0) {
                            nx.sign = 0; for (int k = 0; k < L; ++k) nx.m[k] = 0;
                        } else if (cmp > 0) {
                            uint64_t out[L];
                            mag_sub_safe(shifted, shifted2, out);
                            nx = make_fixed(1, out);
                        } else {
                            uint64_t out[L];
                            mag_sub_safe(shifted2, shifted, out);
                            nx = make_fixed(-1, out);
                        }
                    }
                    nx = add_fixed(nx, cx);
                    // ny = 2*zx*zy + cy
                    for (int k = 0; k < L; ++k) shifted3[k] = prod3[SCALE_LIMBS + k];
                    // multiply shifted3 by 2
                    {
                        unsigned __int128 carry = 0;
                        for (int k = 0; k < L; ++k) {
                            unsigned __int128 cur = (unsigned __int128)shifted3[k] * 2 + carry;
                            shifted3[k] = (uint64_t)cur;
                            carry = cur >> 64;
                        }
                    }
                    int sgn = (zx.sign == 0 || zy.sign == 0) ? 0 : (zx.sign * zy.sign);
                    Fixed ny = make_fixed(sgn, shifted3);
                    ny = add_fixed(ny, cy);
                    zx = nx;
                    zy = ny;
                    // Escape check on the new z: |z|^2 > 4, i.e. prod_x+prod_y > 4*2^(2*SCALE_BITS)
                    {
                        mul_full(zx.m, zx.m, prod);
                        mul_full(zy.m, zy.m, prod2);
                        uint64_t sum[2 * L + 1];
                        unsigned __int128 carry = 0;
                        for (int k = 0; k < 2 * L; ++k) {
                            unsigned __int128 s = (unsigned __int128)prod[k] + prod2[k] + carry;
                            sum[k] = (uint64_t)s;
                            carry = s >> 64;
                        }
                        sum[2 * L] = (uint64_t)carry;
                        int thr = 2 * SCALE_LIMBS;
                        bool escaped = false;
                        for (int k = 2 * L; k > thr; --k) if (sum[k]) escaped = true;
                        if (!escaped && sum[thr] > 4) escaped = true;
                        else if (!escaped && sum[thr] == 4) {
                            for (int k = 0; k < thr; ++k) if (sum[k]) { escaped = true; break; }
                        }
                        if (escaped) { cnt = (uint16_t)step; break; }
                    }
                    if (i == 0 && j == 120 && step <= 6) {
                        double dxv = 0, dyv = 0;
                        for (int k = 0; k < L; ++k) { dxv += (double)zx.m[k] * std::ldexp(1.0, 64 * k - SCALE_BITS); dyv += (double)zy.m[k] * std::ldexp(1.0, 64 * k - SCALE_BITS); }
                        std::cerr << "step " << step << " z=" << (zx.sign * dxv) << "," << (zy.sign * dyv) << " cx=" << (cx.sign) << std::endl;
                    }
                }
                if (i == 0 && j == 120) {
                    // debug print last z
                    double dxv = 0, dyv = 0;
                    for (int k = 0; k < L; ++k) { dxv += (double)zx.m[k] * std::ldexp(1.0, 64 * k - SCALE_BITS); dyv += (double)zy.m[k] * std::ldexp(1.0, 64 * k - SCALE_BITS); }
                    std::cerr << "debug cnt=" << cnt << " zx=" << (zx.sign * dxv) << " zy=" << (zy.sign * dyv) << " cx=" << cx.sign << std::endl;
                }
                counts[i * 240 + j] = cnt;
            }
        }
    }

    std::ofstream out("counts.bin", std::ios::binary);
    if (!out) return 1;
    for (uint16_t v : counts) {
        out.put((char)(uint8_t)(v & 0xFF));
        out.put((char)(uint8_t)((v >> 8) & 0xFF));
    }
    out.close();
    long long inside = 0;
    long long smallest = -1;
    long long total = 0;
    for (uint16_t v : counts) {
        total += v;
        if (v == 0) ++inside;
        else if (smallest < 0 || (long long)v < smallest) smallest = v;
    }
    std::ofstream js("results.json");
    if (!js) return 1;
    js << "{\"inside\": " << inside << ", \"smallest\": " << smallest << ", \"total\": " << total << "}\n";
    return 0;
}
