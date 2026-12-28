#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct BigFloat {
    bool neg = false;
    std::uint64_t mag[5] = {0, 0, 0, 0, 0};
};

bool is_zero(const BigFloat& a) {
    for (int i = 0; i < 5; ++i) {
        if (a.mag[i] != 0) return false;
    }
    return true;
}

int compare_mag(const BigFloat& a, const BigFloat& b) {
    for (int i = 4; i >= 0; --i) {
        if (a.mag[i] < b.mag[i]) return -1;
        if (a.mag[i] > b.mag[i]) return 1;
    }
    return 0;
}

int compare(const BigFloat& a, const BigFloat& b) {
    bool az = is_zero(a);
    bool bz = is_zero(b);
    if (az && bz) return 0;
    if (az) return b.neg ? 1 : -1;
    if (bz) return a.neg ? -1 : 1;
    if (a.neg != b.neg) return a.neg ? -1 : 1;
    int c = compare_mag(a, b);
    return a.neg ? -c : c;
}

int sign_of(const BigFloat& a) {
    if (is_zero(a)) return 0;
    return a.neg ? -1 : 1;
}

BigFloat make_zero() {
    BigFloat r;
    r.neg = false;
    return r;
}

BigFloat make_int(long long v) {
    BigFloat r;
    r.neg = false;
    if (v < 0) {
        r.neg = true;
        r.mag[4] = static_cast<std::uint64_t>(-v);
    } else {
        r.mag[4] = static_cast<std::uint64_t>(v);
    }
    return r;
}

BigFloat add(const BigFloat& a, const BigFloat& b) {
    if (a.neg == b.neg) {
        BigFloat r;
        r.neg = a.neg;
        std::uint64_t carry = 0;
        for (int i = 0; i < 5; ++i) {
            __int128 cur = static_cast<__int128>(a.mag[i]) + static_cast<__int128>(b.mag[i]) + static_cast<__int128>(carry);
            r.mag[i] = static_cast<std::uint64_t>(cur);
            carry = static_cast<std::uint64_t>(cur >> 64);
        }
        if (is_zero(r)) r.neg = false;
        return r;
    }
    int c = compare_mag(a, b);
    if (c == 0) return make_zero();
    BigFloat r;
    const BigFloat* big = (c > 0) ? &a : &b;
    const BigFloat* small = (c > 0) ? &b : &a;
    r.neg = big->neg;
    std::uint64_t borrow = 0;
    for (int i = 0; i < 5; ++i) {
        __int128 cur = static_cast<__int128>(big->mag[i]) - static_cast<__int128>(small->mag[i]) - static_cast<__int128>(borrow);
        if (cur < 0) {
            r.mag[i] = static_cast<std::uint64_t>(cur + (static_cast<__int128>(1) << 64));
            borrow = 1;
        } else {
            r.mag[i] = static_cast<std::uint64_t>(cur);
            borrow = 0;
        }
    }
    if (is_zero(r)) r.neg = false;
    return r;
}

BigFloat sub(const BigFloat& a, const BigFloat& b) {
    BigFloat nb = b;
    if (!is_zero(nb)) nb.neg = !nb.neg;
    return add(a, nb);
}

BigFloat mul(const BigFloat& a, const BigFloat& b) {
    BigFloat r;
    r.neg = a.neg ^ b.neg;
    std::uint64_t prod[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < 5; ++i) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < 5; ++j) {
            unsigned __int128 cur = static_cast<unsigned __int128>(a.mag[i]) * static_cast<unsigned __int128>(b.mag[j]) + static_cast<unsigned __int128>(prod[i + j]) + carry;
            prod[i + j] = static_cast<std::uint64_t>(cur);
            carry = cur >> 64;
        }
        int k = i + 5;
        while (carry != 0 && k < 10) {
            unsigned __int128 cur = static_cast<unsigned __int128>(prod[k]) + carry;
            prod[k] = static_cast<std::uint64_t>(cur);
            carry = cur >> 64;
            ++k;
        }
    }
    for (int i = 0; i < 5; ++i) r.mag[i] = prod[i + 4];
    if (is_zero(r)) r.neg = false;
    return r;
}

BigFloat div_small(const BigFloat& a, std::uint64_t d) {
    BigFloat r = a;
    std::uint64_t rem = 0;
    for (int i = 4; i >= 0; --i) {
        __int128 cur = (static_cast<__int128>(rem) << 64) | static_cast<__int128>(r.mag[i]);
        r.mag[i] = static_cast<std::uint64_t>(cur / static_cast<__int128>(d));
        rem = static_cast<std::uint64_t>(cur % static_cast<__int128>(d));
    }
    if (is_zero(r)) r.neg = false;
    return r;
}

BigFloat divide(const BigFloat& a, const BigFloat& b) {
    if (is_zero(a)) return make_zero();
    BigFloat r;
    r.neg = a.neg ^ b.neg;
    std::uint64_t num[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < 5; ++i) num[4 + i] = a.mag[i];
    std::uint64_t denom[5] = {b.mag[0], b.mag[1], b.mag[2], b.mag[3], b.mag[4]};
    std::uint64_t quot[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    std::uint64_t rem[6] = {0, 0, 0, 0, 0, 0};
    for (int bitPos = 9 * 64 - 1; bitPos >= 0; --bitPos) {
        std::uint64_t carryBit = 0;
        for (int i = 0; i < 6; ++i) {
            std::uint64_t newCarry = rem[i] >> 63;
            rem[i] = (rem[i] << 1) | carryBit;
            carryBit = newCarry;
        }
        int limb = bitPos / 64;
        int offset = bitPos % 64;
        if (((num[limb] >> offset) & 1ULL) != 0ULL) rem[0] |= 1ULL;
        int cmp = 0;
        for (int i = 5; i >= 0; --i) {
            std::uint64_t dval = (i < 5) ? denom[i] : 0ULL;
            if (rem[i] > dval) { cmp = 1; break; }
            if (rem[i] < dval) { cmp = -1; break; }
        }
        if (cmp >= 0) {
            std::uint64_t borrow = 0;
            for (int i = 0; i < 6; ++i) {
                std::uint64_t dval = (i < 5) ? denom[i] : 0ULL;
                __int128 cur = static_cast<__int128>(rem[i]) - static_cast<__int128>(dval) - static_cast<__int128>(borrow);
                if (cur < 0) {
                    rem[i] = static_cast<std::uint64_t>(cur + (static_cast<__int128>(1) << 64));
                    borrow = 1;
                } else {
                    rem[i] = static_cast<std::uint64_t>(cur);
                    borrow = 0;
                }
            }
            quot[limb] |= (1ULL << offset);
        }
    }
    for (int i = 0; i < 5; ++i) r.mag[i] = quot[i];
    if (is_zero(r)) r.neg = false;
    return r;
}

BigFloat midpoint(const BigFloat& lo, const BigFloat& hi) {
    BigFloat s = add(lo, hi);
    for (int i = 0; i < 4; ++i) {
        s.mag[i] = (s.mag[i] >> 1) | (s.mag[i + 1] << 63);
    }
    s.mag[4] >>= 1;
    if (is_zero(s)) s.neg = false;
    return s;
}

std::string to_decimal(const BigFloat& v, int frac_digits) {
    std::string out;
    if (v.neg && !is_zero(v)) out += '-';
    out += std::to_string(v.mag[4]);
    if (frac_digits > 0) {
        out += '.';
        std::uint64_t frac[4] = {v.mag[0], v.mag[1], v.mag[2], v.mag[3]};
        for (int d = 0; d < frac_digits; ++d) {
            __int128 carry = 0;
            for (int i = 0; i < 4; ++i) {
                __int128 cur = static_cast<__int128>(frac[i]) * 10 + carry;
                frac[i] = static_cast<std::uint64_t>(cur);
                carry = cur >> 64;
            }
            out += static_cast<char>('0' + static_cast<int>(carry));
        }
    }
    return out;
}

BigFloat orbit(const BigFloat& a, int m) {
    BigFloat x = make_zero();
    BigFloat one = make_int(1);
    for (int k = 0; k < m; ++k) {
        BigFloat x2 = mul(x, x);
        BigFloat x4 = mul(x2, x2);
        BigFloat term = mul(a, x4);
        x = sub(one, term);
    }
    return x;
}

BigFloat find_next(const BigFloat& prev, bool has_gap, const BigFloat& gap, int m) {
    BigFloat step;
    if (!has_gap) {
        step = div_small(make_int(1), 1000ULL);
    } else {
        step = div_small(gap, 1000ULL);
    }
    BigFloat a_cur = add(prev, step);
    int v_prev_sign = sign_of(orbit(a_cur, m));
    for (int scan = 0; scan < 200000; ++scan) {
        BigFloat a_next = add(a_cur, step);
        int v_sign = sign_of(orbit(a_next, m));
        if (v_sign == 0) return a_next;
        if (v_sign != v_prev_sign) {
            BigFloat lo = a_cur;
            BigFloat hi = a_next;
            int lo_sign = v_prev_sign;
            for (int iter = 0; iter < 170; ++iter) {
                BigFloat mid = midpoint(lo, hi);
                int ms = sign_of(orbit(mid, m));
                if (ms == 0) return mid;
                if (ms == lo_sign) {
                    lo = mid;
                    lo_sign = ms;
                } else {
                    hi = mid;
                }
            }
            return midpoint(lo, hi);
        }
        a_cur = a_next;
        v_prev_sign = v_sign;
    }
    return a_cur;
}

int main() {
    const int nmax = 14;
    std::vector<BigFloat> a(nmax + 1);
    a[1] = make_int(1);
    bool has_gap = false;
    BigFloat prev_gap = make_zero();
    for (int n = 2; n <= nmax; ++n) {
        int m = 1 << n;
        BigFloat nxt = find_next(a[n - 1], has_gap, prev_gap, m);
        a[n] = nxt;
        prev_gap = sub(nxt, a[n - 1]);
        has_gap = true;
    }
    std::vector<BigFloat> delta(nmax + 1);
    for (int n = 3; n <= nmax; ++n) {
        BigFloat num = sub(a[n - 1], a[n - 2]);
        BigFloat den = sub(a[n], a[n - 1]);
        delta[n] = divide(num, den);
    }
    {
        std::ofstream out("steps.csv");
        out << "n,a,delta\n";
        for (int n = 1; n <= 10; ++n) {
            out << n << ',' << to_decimal(a[n], 30) << ',';
            if (n <= 2) {
                out << "0\n";
            } else {
                out << to_decimal(delta[n], 15) << '\n';
            }
        }
    }
    BigFloat d_last = delta[nmax];
    BigFloat d_prev = delta[nmax - 1];
    BigFloat d_prev2 = delta[nmax - 2];
    BigFloat diff_last = sub(d_last, d_prev);
    BigFloat diff_prev = sub(d_prev, d_prev2);
    BigFloat r = divide(diff_last, diff_prev);
    BigFloat one_minus_r = sub(make_int(1), r);
    BigFloat correction = divide(mul(diff_last, r), one_minus_r);
    BigFloat delta_inf = add(d_last, correction);
    BigFloat gap_last = sub(a[nmax], a[nmax - 1]);
    BigFloat denom = sub(delta_inf, make_int(1));
    BigFloat tail = divide(gap_last, denom);
    BigFloat limit = add(a[nmax], tail);
    {
        std::ofstream out("results.json");
        out << "{\"delta\": " << to_decimal(delta_inf, 15) << ", \"limit\": " << to_decimal(limit, 15) << "}\n";
    }
    return 0;
}
