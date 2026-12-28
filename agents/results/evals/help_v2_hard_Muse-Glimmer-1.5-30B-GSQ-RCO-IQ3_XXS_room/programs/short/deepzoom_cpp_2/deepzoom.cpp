#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

// P = 256 bits, stored in 5 limbs (320 bits) as two's complement.
constexpr int kLimbs = 5;
constexpr int kShiftLimbs = 4; // 256 / 64

struct Big {
    std::uint64_t v[kLimbs];
};

bool is_negative(const Big &a) {
    return (a.v[kLimbs - 1] >> 63) != 0;
}

Big negate(const Big &a) {
    Big r;
    std::uint64_t carry = 1;
    for (int i = 0; i < kLimbs; ++i) {
        std::uint64_t nv = ~a.v[i] + carry;
        carry = (nv < ~a.v[i]) ? 1 : 0;
        r.v[i] = nv;
    }
    return r;
}

Big magnitude(const Big &a) {
    return is_negative(a) ? negate(a) : a;
}

Big sub(const Big &a, const Big &b) {
    Big r;
    std::uint64_t borrow = 0;
    for (int i = 0; i < kLimbs; ++i) {
        std::uint64_t av = a.v[i];
        std::uint64_t bv = b.v[i];
        bool under = (av < bv) || (av == bv && borrow != 0);
        r.v[i] = av - bv - borrow;
        borrow = under ? 1 : 0;
    }
    return r;
}

Big add(const Big &a, const Big &b) {
    Big r;
    unsigned __int128 carry = 0;
    for (int i = 0; i < kLimbs; ++i) {
        unsigned __int128 s = (unsigned __int128)a.v[i] + b.v[i] + carry;
        r.v[i] = (std::uint64_t)s;
        carry = s >> 64;
    }
    return r;
}

// (a * b) >> 256, truncation toward zero, a and b signed.
Big mul_shift(const Big &a, const Big &b) {
    bool neg = is_negative(a) != is_negative(b);
    Big ma = magnitude(a);
    Big mb = magnitude(b);
    // Schoolbook with carries for limbs 0..8, keeping only >=4.
    std::uint64_t p[10] = {0};
    for (int i = 0; i < kLimbs; ++i) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < kLimbs; ++j) {
            unsigned __int128 cur = (unsigned __int128)p[i + j] + (unsigned __int128)ma.v[i] * mb.v[j] + carry;
            p[i + j] = (std::uint64_t)cur;
            carry = cur >> 64;
        }
        if (i + kLimbs < 10) p[i + kLimbs] = (std::uint64_t)carry;
    }
    Big r;
    for (int k = 0; k < kLimbs; ++k) r.v[k] = p[k + kShiftLimbs];
    if (neg) r = negate(r);
    return r;
}

Big mul_by_small(const std::uint64_t small, int sign, const Big &mag) {
    // mag is magnitude (non-negative). Returns signed Big.
    Big r;
    unsigned __int128 carry = 0;
    for (int i = 0; i < kLimbs; ++i) {
        unsigned __int128 cur = (unsigned __int128)mag.v[i] * small + carry;
        r.v[i] = (std::uint64_t)cur;
        carry = cur >> 64;
    }
    if (sign < 0) r = negate(r);
    return r;
}

double approx_value(const Big &a) {
    // Use highest nonzero limb and the next one; lower limbs contribute < 2^-64 relative.
    Big m = magnitude(a);
    int h = kLimbs - 1;
    while (h > 0 && m.v[h] == 0) --h;
    double v = (double)m.v[h];
    if (h > 0) v += (double)m.v[h - 1] * 5.421010862427521e-20; // 2^-64
    v = std::ldexp(v, 64 * h - 256);
    if (is_negative(a)) v = -v;
    return v;
}

bool exact_escape(const Big &zr, const Big &zi) {
    // |z| > 2  <=> zr^2 + zi^2 > 2^514
    Big mr = magnitude(zr);
    Big mi = magnitude(zi);
    std::uint64_t sr[10] = {0};
    std::uint64_t si[10] = {0};
    for (int i = 0; i < kLimbs; ++i) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < kLimbs; ++j) {
            unsigned __int128 cur = (unsigned __int128)sr[i + j] + (unsigned __int128)mr.v[i] * mr.v[j] + carry;
            sr[i + j] = (std::uint64_t)cur;
            carry = cur >> 64;
        }
        if (i + kLimbs < 10) sr[i + kLimbs] = (std::uint64_t)carry;
    }
    for (int i = 0; i < kLimbs; ++i) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < kLimbs; ++j) {
            unsigned __int128 cur = (unsigned __int128)si[i + j] + (unsigned __int128)mi.v[i] * mi.v[j] + carry;
            si[i + j] = (std::uint64_t)cur;
            carry = cur >> 64;
        }
        if (i + kLimbs < 10) si[i + kLimbs] = (std::uint64_t)carry;
    }
    // Sum
    std::uint64_t sum[10];
    unsigned __int128 carry = 0;
    for (int i = 0; i < 10; ++i) {
        unsigned __int128 cur = (unsigned __int128)sr[i] + si[i] + carry;
        sum[i] = (std::uint64_t)cur;
        carry = cur >> 64;
    }
    // Compare with threshold: limb 8 = 4, others 0.
    for (int i = 9; i >= 0; --i) {
        std::uint64_t thr = (i == 8) ? 4ULL : 0ULL;
        if (sum[i] > thr) return true;
        if (sum[i] < thr) return false;
    }
    return false; // equal is not > 2
}

std::vector<std::uint64_t> trim_vec(std::vector<std::uint64_t> a) {
    while (a.size() > 1 && a.back() == 0) a.pop_back();
    return a;
}

// Parse decimal string, return N (integer of digits) and sign, and number of fractional digits.
void parse_decimal(const std::string &s, std::vector<std::uint64_t> &digits_int, int &sign, int &frac_digits) {
    sign = 1;
    std::size_t pos = 0;
    if (pos < s.size() && s[pos] == '-') { sign = -1; ++pos; }
    std::vector<std::uint64_t> a(1, 0);
    frac_digits = 0;
    bool frac = false;
    for (; pos < s.size(); ++pos) {
        if (s[pos] == '.') { frac = true; continue; }
        if (s[pos] < '0' || s[pos] > '9') continue;
        if (frac) ++frac_digits;
        int d = s[pos] - '0';
        // a = a*10 + d
        std::uint64_t carry = (std::uint64_t)d;
        for (std::size_t i = 0; i < a.size(); ++i) {
            unsigned __int128 cur = (unsigned __int128)a[i] * 10 + carry;
            a[i] = (std::uint64_t)cur;
            carry = (std::uint64_t)(cur >> 64);
        }
        if (carry) a.push_back(carry);
    }
    digits_int = trim_vec(a);
}

// Divide a (little endian) by 10 repeatedly `times` times, return quotient and remainders.
std::vector<std::uint64_t> divide_by_10_pow(std::vector<std::uint64_t> a, int times, std::vector<std::uint64_t> &rems) {
    rems.clear();
    for (int t = 0; t < times; ++t) {
        std::uint64_t rem = 0;
        for (std::size_t i = a.size(); i > 0; --i) {
            std::size_t idx = i - 1;
            unsigned __int128 cur = (unsigned __int128)rem << 64 | a[idx];
            a[idx] = (std::uint64_t)(cur / 10);
            rem = (std::uint64_t)(cur % 10);
        }
        rems.push_back(rem);
        a = trim_vec(a);
    }
    return a;
}

Big rounded_scaled(const std::vector<std::uint64_t> &num, int power_of_10, int sign) {
    // numerator = num << 256
    std::vector<std::uint64_t> a;
    a.assign(kShiftLimbs, 0);
    a.insert(a.end(), num.begin(), num.end());
    std::vector<std::uint64_t> rems;
    std::vector<std::uint64_t> q = divide_by_10_pow(a, power_of_10, rems);
    bool round_up = false;
    if (rems.size() == (std::size_t)power_of_10) {
        std::uint64_t most = rems.back();
        if (most > 5) round_up = true;
        else if (most == 5) {
            for (std::size_t i = 0; i + 1 < rems.size(); ++i) {
                if (rems[i] != 0) { round_up = true; break; }
            }
        }
    }
    Big r;
    for (int i = 0; i < kLimbs; ++i) r.v[i] = (i < (int)q.size()) ? q[i] : 0ULL;
    if (round_up) {
        // add 1
        std::uint64_t carry = 1;
        for (int i = 0; i < kLimbs && carry; ++i) {
            std::uint64_t nv = r.v[i] + carry;
            carry = (nv < r.v[i]) ? 1 : 0;
            r.v[i] = nv;
        }
    }
    if (sign < 0) r = negate(r);
    return r;
}

} // namespace

int main() {
    std::ifstream in("centre.txt");
    if (!in) return 1;
    std::string line;
    std::string xs, ys;
    while (std::getline(in, line)) {
        if (line.size() >= 2 && line[0] == 'x') {
            std::size_t p = line.find_first_of("0123456789-");
            xs = line.substr(p);
        } else if (line.size() >= 2 && line[0] == 'y') {
            std::size_t p = line.find_first_of("0123456789-");
            ys = line.substr(p);
        }
    }
    std::vector<std::uint64_t> nx, ny;
    int sx, sy, fx, fy;
    parse_decimal(xs, nx, sx, fx);
    parse_decimal(ys, ny, sy, fy);
    Big centre_x = rounded_scaled(nx, fx, sx);
    Big centre_y = rounded_scaled(ny, fy, sy);
    // Unit U = round(3 * 2^256 / 10^52)
    std::vector<std::uint64_t> three(1, 3);
    Big unit = rounded_scaled(three, 52, 1);

    std::vector<std::uint16_t> counts(240 * 160, 0);

#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < 160; ++i) {
        for (int j = 0; j < 240; ++j) {
            Big cr = add(centre_x, mul_by_small((std::uint64_t)(j - 120 < 0 ? -(j - 120) : j - 120), (j - 120 < 0 ? -1 : 1), unit));
            Big ci = add(centre_y, mul_by_small((std::uint64_t)(80 - i < 0 ? -(80 - i) : 80 - i), (80 - i < 0 ? -1 : 1), unit));
            Big zr{};
            Big zi{};
            for (int k = 0; k < kLimbs; ++k) { zr.v[k] = 0; zi.v[k] = 0; }
            std::uint16_t cnt = 0;
            for (int step = 1; step <= 5000; ++step) {
                Big pr = mul_shift(zr, zr);
                Big pi = mul_shift(zi, zi);
                Big pm = mul_shift(zr, zi);
                zr = add(sub(pr, pi), cr);
                // zi = 2*pm + ci : shift left by 1
                Big two_pm;
                std::uint64_t carry = 0;
                for (int k = 0; k < kLimbs; ++k) {
                    std::uint64_t nv = (pm.v[k] << 1) | carry;
                    carry = pm.v[k] >> 63;
                    two_pm.v[k] = nv;
                }
                zi = add(two_pm, ci);
                double ar = approx_value(zr);
                double ai = approx_value(zi);
                double sq = ar * ar + ai * ai;
                bool escaped;
                if (sq > 4.000000001) escaped = true;
                else if (sq < 3.999999999) escaped = false;
                else escaped = exact_escape(zr, zi);
                if (escaped) { cnt = (std::uint16_t)step; break; }
            }
            counts[(std::size_t)i * 240 + (std::size_t)j] = cnt;
        }
    }

    std::ofstream out("counts.bin", std::ios::binary);
    for (std::size_t idx = 0; idx < counts.size(); ++idx) {
        std::uint16_t c = counts[idx];
        unsigned char b0 = (unsigned char)(c & 0xFF);
        unsigned char b1 = (unsigned char)((c >> 8) & 0xFF);
        out.put((char)b0);
        out.put((char)b1);
    }
    out.close();

    long long inside = 0;
    long long smallest = 0;
    bool have_smallest = false;
    long long total = 0;
    for (std::uint16_t c : counts) {
        total += c;
        if (c == 0) ++inside;
        else if (!have_smallest || c < smallest) { smallest = c; have_smallest = true; }
    }
    if (!have_smallest) smallest = 0;
    std::ofstream js("results.json");
    js << "{\"inside\": " << inside << ", \"smallest\": " << smallest << ", \"total\": " << total << "}\n";
    return 0;
}
