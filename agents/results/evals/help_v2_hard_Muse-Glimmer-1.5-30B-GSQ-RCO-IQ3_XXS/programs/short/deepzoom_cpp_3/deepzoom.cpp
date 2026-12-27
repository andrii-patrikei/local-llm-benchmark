#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <omp.h>

// Fixed-point big numbers: value = sign * magnitude / 2^P, P = 1024 (multiple of 64).
constexpr int LIMBS = 20;
constexpr int P_SHIFT = 16; // P / 64

struct Big {
    int sign; // -1, 0, +1
    uint64_t mag[LIMBS];
};

static void mag_zero(uint64_t* a) { for (int i = 0; i < LIMBS; ++i) a[i] = 0; }
static bool mag_is_zero(const uint64_t* a) {
    for (int i = 0; i < LIMBS; ++i) if (a[i] != 0) return false;
    return true;
}
static int mag_cmp(const uint64_t* a, const uint64_t* b) {
    for (int i = LIMBS - 1; i >= 0; --i) {
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    }
    return 0;
}
static void mag_add(const uint64_t* a, const uint64_t* b, uint64_t* out) {
    __uint128_t carry = 0;
    for (int i = 0; i < LIMBS; ++i) {
        __uint128_t s = (__uint128_t)a[i] + b[i] + carry;
        out[i] = (uint64_t)s;
        carry = s >> 64;
    }
}
static void mag_sub(const uint64_t* a, const uint64_t* b, uint64_t* out) { // a >= b
    uint64_t borrow = 0;
    for (int i = 0; i < LIMBS; ++i) {
        __int128 cur = (__int128)a[i] - (__int128)b[i] - (__int128)borrow;
        if (cur < 0) {
            cur += (__int128)1 << 64;
            borrow = 1;
        } else {
            borrow = 0;
        }
        out[i] = (uint64_t)cur;
    }
}
static void add_signed(const Big& a, const Big& b, Big& out) {
    if (a.sign == 0) { out = b; return; }
    if (b.sign == 0) { out = a; return; }
    if (a.sign == b.sign) {
        mag_add(a.mag, b.mag, out.mag);
        out.sign = a.sign;
        if (mag_is_zero(out.mag)) out.sign = 0;
        return;
    }
    int c = mag_cmp(a.mag, b.mag);
    if (c == 0) { mag_zero(out.mag); out.sign = 0; return; }
    if (c > 0) { mag_sub(a.mag, b.mag, out.mag); out.sign = a.sign; }
    else { mag_sub(b.mag, a.mag, out.mag); out.sign = b.sign; }
    if (mag_is_zero(out.mag)) out.sign = 0;
}
static void mul_shift(const Big& a, const Big& b, Big& out) {
    if (a.sign == 0 || b.sign == 0) { mag_zero(out.mag); out.sign = 0; return; }
    uint64_t prod[2 * LIMBS];
    for (int i = 0; i < 2 * LIMBS; ++i) prod[i] = 0;
    for (int i = 0; i < LIMBS; ++i) {
        if (a.mag[i] == 0) continue;
        __uint128_t carry = 0;
        for (int j = 0; j < LIMBS; ++j) {
            __uint128_t cur = (__uint128_t)a.mag[i] * b.mag[j] + prod[i + j] + carry;
            prod[i + j] = (uint64_t)cur;
            carry = cur >> 64;
        }
        int k = i + LIMBS;
        while (carry != 0 && k < 2 * LIMBS) {
            __uint128_t cur = (__uint128_t)prod[k] + carry;
            prod[k] = (uint64_t)cur;
            carry = cur >> 64;
            ++k;
        }
    }
    // shift right by P bits = P_SHIFT limbs
    for (int i = 0; i < LIMBS; ++i) {
        int idx = i + P_SHIFT;
        out.mag[i] = idx < 2 * LIMBS ? prod[idx] : 0;
    }
    out.sign = (a.sign == b.sign) ? 1 : -1;
    if (mag_is_zero(out.mag)) out.sign = 0;
}
static Big parse_decimal(const std::string& s) {
    Big out;
    mag_zero(out.mag);
    out.sign = 1;
    size_t pos = 0;
    if (pos < s.size() && s[pos] == '-') { out.sign = -1; ++pos; }
    else if (pos < s.size() && s[pos] == '+') { ++pos; }
    std::string digits;
    int frac_len = 0;
    bool in_frac = false;
    for (; pos < s.size(); ++pos) {
        if (s[pos] == '.') { in_frac = true; continue; }
        if (s[pos] < '0' || s[pos] > '9') continue;
        digits.push_back(s[pos]);
        if (in_frac) ++frac_len;
    }
    // D = integer value of digits
    uint64_t d[LIMBS];
    mag_zero(d);
    for (char ch : digits) {
        // d = d*10 + digit
        uint64_t carry = (uint64_t)(ch - '0');
        for (int i = 0; i < LIMBS; ++i) {
            __uint128_t cur = (__uint128_t)d[i] * 10 + carry;
            d[i] = (uint64_t)cur;
            carry = (uint64_t)(cur >> 64);
        }
    }
    // Q = D << P
    uint64_t q[LIMBS];
    mag_zero(q);
    for (int i = 0; i < LIMBS - P_SHIFT; ++i) q[i + P_SHIFT] = d[i];
    // divide by 10^frac_len (repeated division by 10)
    for (int iter = 0; iter < frac_len; ++iter) {
        __uint128_t rem = 0;
        for (int i = LIMBS - 1; i >= 0; --i) {
            __uint128_t cur = (rem << 64) | q[i];
            q[i] = (uint64_t)(cur / 10);
            rem = cur % 10;
        }
    }
    out.mag[LIMBS - 1] = q[LIMBS - 1];
    for (int i = 0; i < LIMBS - 1; ++i) out.mag[i] = q[i];
    if (mag_is_zero(out.mag)) out.sign = 0;
    return out;
}
static __float128 big_to_quad(const Big& a) {
    __float128 v = 0;
    const __float128 two64 = (__float128)18446744073709551616.0L;
    for (int i = LIMBS - 1; i >= 0; --i) {
        v = v * two64 + (__float128)a.mag[i];
    }
    // v = magnitude * 2^P ; divide by 2^P
    __float128 scale = 1;
    for (int i = 0; i < P_SHIFT; ++i) scale *= two64;
    v /= scale;
    if (a.sign < 0) v = -v;
    return v;
}

int main() {
    std::ifstream in("centre.txt");
    std::string line, xs, ys;
    while (in >> line) {
        if (line == "x") in >> xs;
        else if (line == "y") in >> ys;
    }
    Big cx = parse_decimal(xs);
    Big cy = parse_decimal(ys);

    const int MAXIT = 5000;
    // Reference orbit for c0, in quad, stored.
    std::vector<__float128> rx(MAXIT + 1), ry(MAXIT + 1);
    rx[0] = 0; ry[0] = 0;
    Big zx; mag_zero(zx.mag); zx.sign = 0;
    Big zy; mag_zero(zy.mag); zy.sign = 0;
    for (int k = 1; k <= MAXIT; ++k) {
        Big t1, t2, nx, ny;
        mul_shift(zx, zx, t1);
        mul_shift(zy, zy, t2);
        // Compute nx = zx^2 - zy^2 + cx ; ny = 2*zx*zy + cy
        Big neg_t2 = t2; neg_t2.sign = -neg_t2.sign;
        Big diff; add_signed(t1, neg_t2, diff);
        add_signed(diff, cx, nx);
        Big prod; mul_shift(zx, zy, prod);
        Big two_prod; mag_zero(two_prod.mag); two_prod.sign = prod.sign;
        // two_prod = 2*prod (shift magnitude by 1 bit)
        uint64_t carry = 0;
        for (int i = 0; i < LIMBS; ++i) {
            uint64_t newcarry = prod.mag[i] >> 63;
            two_prod.mag[i] = (prod.mag[i] << 1) | carry;
            carry = newcarry;
        }
        add_signed(two_prod, cy, ny);
        zx = nx; zy = ny;
        rx[k] = big_to_quad(zx);
        ry[k] = big_to_quad(zy);
    }

    // dc unit: 3e-52 as __float128
    __float128 unit = 1;
    for (int i = 0; i < 52; ++i) unit /= (__float128)10.0L;
    unit *= (__float128)3.0L;

    std::vector<uint16_t> counts(160 * 240);
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < 160; ++i) {
        for (int j = 0; j < 240; ++j) {
            __float128 dcx = (__float128)(j - 120) * unit;
            __float128 dcy = (__float128)(80 - i) * unit;
            __float128 dx = 0, dy = 0;
            uint16_t cnt = 0;
            for (int k = 1; k <= MAXIT; ++k) {
                __float128 rpx = rx[k - 1];
                __float128 rpy = ry[k - 1];
                __float128 ndx = 2 * rpx * dx - 2 * rpy * dy + dx * dx - dy * dy + dcx;
                __float128 ndy = 2 * rpx * dy + 2 * rpy * dx + 2 * dx * dy + dcy;
                dx = ndx; dy = ndy;
                __float128 zx = rx[k] + dx;
                __float128 zy = ry[k] + dy;
                __float128 m2 = zx * zx + zy * zy;
                if (m2 > (__float128)4.0L) { cnt = (uint16_t)k; break; }
            }
            counts[(size_t)i * 240 + j] = cnt;
        }
    }

    std::ofstream out("counts.bin", std::ios::binary);
    for (uint16_t c : counts) {
        uint8_t lo = (uint8_t)(c & 0xFF);
        uint8_t hi = (uint8_t)((c >> 8) & 0xFF);
        out.put((char)lo);
        out.put((char)hi);
    }
    long long inside = 0;
    long long smallest = -1;
    long long total = 0;
    for (uint16_t c : counts) {
        total += c;
        if (c == 0) ++inside;
        else if (smallest < 0 || c < smallest) smallest = c;
    }
    if (smallest < 0) smallest = 0;
    std::ofstream js("results.json");
    js << "{\"inside\": " << inside << ", \"smallest\": " << smallest << ", \"total\": " << total << "}\n";
    return 0;
}
