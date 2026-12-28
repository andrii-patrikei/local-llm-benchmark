#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <cmath>

struct Num {
    bool neg = false;
    uint64_t m[5] = {0, 0, 0, 0, 0}; // magnitude, scale 2^256
};

static int cmp_mag(const Num& a, const Num& b) {
    for (int i = 4; i >= 0; --i) {
        if (a.m[i] != b.m[i]) return a.m[i] > b.m[i] ? 1 : -1;
    }
    return 0;
}
static Num add_mag(const Num& a, const Num& b) {
    Num r; r.neg = false;
    __int128 carry = 0;
    for (int i = 0; i < 5; ++i) {
        __int128 s = (__int128)a.m[i] + (__int128)b.m[i] + carry;
        r.m[i] = (uint64_t)s;
        carry = s >> 64;
    }
    return r;
}
static Num sub_mag(const Num& a, const Num& b) { // assume a>=b
    Num r; r.neg = false;
    __int128 borrow = 0;
    for (int i = 0; i < 5; ++i) {
        __int128 d = (__int128)a.m[i] - (__int128)b.m[i] - borrow;
        if (d < 0) { d += (__int128)1 << 64; borrow = 1; }
        else borrow = 0;
        r.m[i] = (uint64_t)d;
    }
    return r;
}
static bool is_zero(const Num& a) {
    for (int i = 0; i < 5; ++i) if (a.m[i]) return false;
    return true;
}
static Num add_signed(const Num& a, const Num& b) {
    if (a.neg == b.neg) {
        Num r = add_mag(a, b);
        r.neg = a.neg && !is_zero(r);
        return r;
    }
    int c = cmp_mag(a, b);
    if (c == 0) return Num{};
    if (c > 0) {
        Num r = sub_mag(a, b);
        r.neg = a.neg && !is_zero(r);
        return r;
    }
    Num r = sub_mag(b, a);
    r.neg = b.neg && !is_zero(r);
    return r;
}
static Num sub_signed(const Num& a, const Num& b) {
    Num nb = b; nb.neg = !b.neg;
    if (is_zero(b)) nb.neg = false;
    return add_signed(a, nb);
}
// multiply magnitudes, result scaled by 2^256, rounding to nearest (half up)
static Num mul_mag(const Num& a, const Num& b) {
    uint64_t prod[10] = {0};
    for (int i = 0; i < 5; ++i) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < 5; ++j) {
            unsigned __int128 cur = (unsigned __int128)prod[i + j] + (unsigned __int128)a.m[i] * (unsigned __int128)b.m[j] + carry;
            prod[i + j] = (uint64_t)cur;
            carry = cur >> 64;
        }
        // propagate carry
        int k = i + 5;
        while (carry && k < 10) {
            unsigned __int128 cur = (unsigned __int128)prod[k] + carry;
            prod[k] = (uint64_t)cur;
            carry = cur >> 64;
            ++k;
        }
    }
    Num r; r.neg = false;
    for (int i = 0; i < 5; ++i) r.m[i] = prod[i + 4];
    // rounding: dropped bit 255 is top bit of prod[3]
    if (prod[3] >> 63) {
        __int128 carry = 1;
        for (int i = 0; i < 5 && carry; ++i) {
            __int128 cur = (__int128)r.m[i] + carry;
            r.m[i] = (uint64_t)cur;
            carry = cur >> 64;
        }
    }
    return r;
}
static Num mul_signed(const Num& a, const Num& b) {
    Num r = mul_mag(a, b);
    r.neg = (a.neg != b.neg) && !is_zero(r);
    return r;
}
static Num double_mag(const Num& a) {
    Num r = a;
    __int128 carry = 0;
    for (int i = 0; i < 5; ++i) {
        __int128 cur = (__int128)a.m[i] * 2 + carry;
        r.m[i] = (uint64_t)cur;
        carry = cur >> 64;
    }
    r.neg = a.neg && !is_zero(r);
    return r;
}
static long double to_ld(const Num& a) {
    long double v = 0;
    // value = sum m[i] * 2^(64i-256)
    for (int i = 4; i >= 0; --i) {
        v = v * 18446744073709551616.0L; // 2^64
        v += (long double)a.m[i];
    }
    // Horner gives sum m[i] * 2^(64i); divide by 2^256.
    v = ldexpl(v, -256);
    return a.neg ? -v : v;
}
// parse decimal string like "-0.101..." into Num with scale 2^256, rounding down magnitude
static Num parse_decimal(const std::string& s) {
    bool neg = false;
    size_t pos = 0;
    if (pos < s.size() && s[pos] == '-') { neg = true; ++pos; }
    // big integer D (little endian uint64) of all digits
    std::vector<uint64_t> d(1, 0);
    int frac_digits = 0;
    bool in_frac = false;
    for (; pos < s.size(); ++pos) {
        char c = s[pos];
        if (c == '.') { in_frac = true; continue; }
        if (c < '0' || c > '9') continue;
        if (in_frac) ++frac_digits;
        uint64_t digit = (uint64_t)(c - '0');
        __int128 carry = digit;
        for (size_t i = 0; i < d.size(); ++i) {
            __int128 cur = (__int128)d[i] * 10 + carry;
            d[i] = (uint64_t)cur;
            carry = cur >> 64;
        }
        while (carry) { d.push_back((uint64_t)carry); carry >>= 64; }
    }
    // shift left 256 bits: insert 4 zero limbs at low end
    d.insert(d.begin(), 4, 0);
    // divide by 10 frac_digits times (floor)
    for (int t = 0; t < frac_digits; ++t) {
        __int128 rem = 0;
        for (size_t i = d.size(); i-- > 0;) {
            __int128 cur = rem * ((__int128)1 << 64) + d[i];
            d[i] = (uint64_t)(cur / 10);
            rem = cur % 10;
        }
        while (d.size() > 1 && d.back() == 0) d.pop_back();
    }
    Num r; r.neg = neg;
    for (int i = 0; i < 5; ++i) r.m[i] = i < (int)d.size() ? d[i] : 0;
    if (is_zero(r)) r.neg = false;
    return r;
}
static Num make_s() { // 3e-52 scaled
    std::vector<uint64_t> d(1, 3);
    d.insert(d.begin(), 4, 0); // <<256
    for (int t = 0; t < 52; ++t) {
        __int128 rem = 0;
        for (size_t i = d.size(); i-- > 0;) {
            __int128 cur = rem * ((__int128)1 << 64) + d[i];
            d[i] = (uint64_t)(cur / 10);
            rem = cur % 10;
        }
        while (d.size() > 1 && d.back() == 0) d.pop_back();
    }
    Num r; r.neg = false;
    for (int i = 0; i < 5; ++i) r.m[i] = i < (int)d.size() ? d[i] : 0;
    return r;
}
static Num mul_small(const Num& a, long long k) { // a * k, k may be negative
    if (k == 0) return Num{};
    bool neg = a.neg != (k < 0);
    unsigned long long ak = k < 0 ? (unsigned long long)(-k) : (unsigned long long)k;
    Num r; r.neg = false;
    __int128 carry = 0;
    for (int i = 0; i < 5; ++i) {
        __int128 cur = (__int128)a.m[i] * ak + carry;
        r.m[i] = (uint64_t)cur;
        carry = cur >> 64;
    }
    r.neg = neg;
    return r;
}

int main() {
    std::ifstream in("centre.txt");
    if (!in) return 1;
    std::string line1, line2;
    if (!std::getline(in, line1)) return 1;
    if (!std::getline(in, line2)) return 1;
    // format "x ..." / "y ..."
    std::string xs, ys;
    {
        size_t p = line1.find_first_of("0123456789-");
        if (p != std::string::npos) xs = line1.substr(p);
        size_t q = line2.find_first_of("0123456789-");
        if (q != std::string::npos) ys = line2.substr(q);
    }
    // trim trailing whitespace
    while (!xs.empty() && (xs.back() == ' ' || xs.back() == '\r' || xs.back() == '\t')) xs.pop_back();
    while (!ys.empty() && (ys.back() == ' ' || ys.back() == '\r' || ys.back() == '\t')) ys.pop_back();
    Num base_x = parse_decimal(xs);
    Num base_y = parse_decimal(ys);
    Num s = make_s();
    Num cx[240], cy[160];
    for (int j = 0; j < 240; ++j) cx[j] = add_signed(base_x, mul_small(s, (long long)j - 120));
    for (int i = 0; i < 160; ++i) cy[i] = add_signed(base_y, mul_small(s, (long long)80 - i));

    std::vector<uint16_t> counts(240 * 160, 0);
    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < 240 * 160; ++idx) {
        int i = idx / 240;
        int j = idx % 240;
        Num zr, zi;
        uint16_t cnt = 0;
        for (int k = 1; k <= 5000; ++k) {
            Num zr2 = mul_signed(zr, zr);
            Num zi2 = mul_signed(zi, zi);
            Num nr = sub_signed(zr2, zi2);
            nr = add_signed(nr, cx[j]);
            Num prod = mul_signed(zr, zi);
            Num ni = double_mag(prod);
            ni = add_signed(ni, cy[i]);
            zr = nr; zi = ni;
            long double dr = to_ld(zr);
            long double di = to_ld(zi);
            long double r2 = dr * dr + di * di;
            bool esc = false;
            if (r2 > 4.000000000000001L) esc = true;
            else if (r2 > 3.999999999999999L) {
                // precise check
                Num sr = mul_signed(zr, zr);
                Num si = mul_signed(zi, zi);
                Num sum = add_signed(sr, si); // positive
                // threshold 4*scale: mag limbs [0,0,0,0,4]
                Num thr; thr.neg = false; thr.m[4] = 4;
                if (cmp_mag(sum, thr) > 0) esc = true;
            }
            if (esc) { cnt = (uint16_t)k; break; }
        }
        counts[idx] = cnt;
    }
    {
        std::ofstream out("counts.bin", std::ios::binary);
        if (!out) return 1;
        for (size_t t = 0; t < counts.size(); ++t) {
            uint16_t v = counts[t];
            char b[2] = {(char)(v & 0xff), (char)((v >> 8) & 0xff)};
            out.write(b, 2);
        }
    }
    long long inside = 0;
    long long smallest = -1;
    long long total = 0;
    for (uint16_t v : counts) {
        total += v;
        if (v == 0) ++inside;
        else if (smallest < 0 || (long long)v < smallest) smallest = v;
    }
    if (smallest < 0) smallest = 0;
    {
        std::ofstream out("results.json");
        if (!out) return 1;
        out << "{\"inside\": " << inside << ", \"smallest\": " << smallest << ", \"total\": " << total << "}\n";
    }
    return 0;
}
