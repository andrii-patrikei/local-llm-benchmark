#include <cstdint>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

struct Fp {
    __int128 m; // value = m / 2^120
};

static const __int128 ONE_M = (__int128)1 << 120;

static Fp fp_add(const Fp& a, const Fp& b) {
    return Fp{a.m + b.m};
}

static Fp fp_sub(const Fp& a, const Fp& b) {
    return Fp{a.m - b.m};
}

static Fp fp_div_small(const Fp& a, long long d) {
    return Fp{a.m / (__int128)d};
}

static Fp fp_from_fraction(__int128 numer, __int128 denom) {
    return Fp{(ONE_M / denom) * numer};
}

static Fp fp_mul(const Fp& a, const Fp& b) {
    if (a.m == 0 || b.m == 0) {
        return Fp{0};
    }
    bool neg = (a.m < 0) != (b.m < 0);
    unsigned __int128 amag = a.m >= 0 ? (unsigned __int128)a.m : (unsigned __int128)(-a.m);
    unsigned __int128 bmag = b.m >= 0 ? (unsigned __int128)b.m : (unsigned __int128)(-b.m);
    uint64_t alo = (uint64_t)amag;
    uint64_t ahi = (uint64_t)(amag >> 64);
    uint64_t blo = (uint64_t)bmag;
    uint64_t bhi = (uint64_t)(bmag >> 64);
    uint64_t res[4] = {0, 0, 0, 0};
    auto add_term = [&](unsigned __int128 term, int shift) {
        unsigned __int128 carry = (unsigned __int128)res[shift] + (uint64_t)term;
        res[shift] = (uint64_t)carry;
        carry = (carry >> 64) + (uint64_t)(term >> 64);
        int idx = shift + 1;
        while (carry != 0 && idx < 4) {
            unsigned __int128 s = (unsigned __int128)res[idx] + carry;
            res[idx] = (uint64_t)s;
            carry = s >> 64;
            ++idx;
        }
    };
    add_term((unsigned __int128)alo * blo, 0);
    add_term((unsigned __int128)alo * bhi, 1);
    add_term((unsigned __int128)ahi * blo, 1);
    add_term((unsigned __int128)ahi * bhi, 2);
    uint64_t rlow = (res[1] >> 56) | (res[2] << 8);
    uint64_t rhigh = (res[2] >> 56) | (res[3] << 8);
    unsigned __int128 mag = ((unsigned __int128)rhigh << 64) | (unsigned __int128)rlow;
    __int128 signed_mag = (__int128)mag;
    if (neg) {
        signed_mag = -signed_mag;
    }
    return Fp{signed_mag};
}

static Fp eval_g(int steps, const Fp& a) {
    Fp x{0};
    Fp one{ONE_M};
    for (int i = 0; i < steps; ++i) {
        Fp x2 = fp_mul(x, x);
        Fp x4 = fp_mul(x2, x2);
        Fp prod = fp_mul(a, x4);
        x = fp_sub(one, prod);
    }
    return x;
}

static Fp bisect(int steps, Fp lo, Fp hi, int iterations) {
    Fp flo = eval_g(steps, lo);
    for (int it = 0; it < iterations; ++it) {
        __int128 sum = lo.m + hi.m;
        Fp mid{sum / 2};
        if (mid.m == lo.m || mid.m == hi.m) {
            break;
        }
        Fp fm = eval_g(steps, mid);
        if (fm.m == 0) {
            return mid;
        }
        if ((flo.m < 0) == (fm.m < 0)) {
            lo = mid;
            flo = fm;
        } else {
            hi = mid;
        }
    }
    __int128 sum = lo.m + hi.m;
    return Fp{sum / 2};
}

static Fp find_next(int n, const Fp& a_prev, const Fp& diff_prev) {
    int steps = 1 << n;
    Fp step = fp_div_small(diff_prev, 20);
    Fp point = fp_add(a_prev, step);
    Fp f = eval_g(steps, point);
    if (f.m == 0) {
        return point;
    }
    for (int scan = 0; scan < 1000; ++scan) {
        Fp nxt = fp_add(point, step);
        Fp fn = eval_g(steps, nxt);
        if (fn.m == 0) {
            return nxt;
        }
        if ((f.m < 0) != (fn.m < 0)) {
            int iters = (n <= 10) ? 100 : 50;
            return bisect(steps, point, nxt, iters);
        }
        point = nxt;
        f = fn;
    }
    return point;
}

static std::string int128_to_string(__int128 v) {
    if (v == 0) {
        return "0";
    }
    std::string s;
    while (v > 0) {
        int digit = (int)(v % 10);
        s.push_back(static_cast<char>('0' + digit));
        v /= 10;
    }
    for (size_t i = 0, j = s.size() - 1; i < j; ++i, --j) {
        char tmp = s[i];
        s[i] = s[j];
        s[j] = tmp;
    }
    return s;
}

static std::string format_fp_30(const Fp& v) {
    __int128 int_part = v.m >> 120;
    unsigned __int128 rem = (unsigned __int128)(v.m - int_part * ONE_M);
    int digits[31];
    for (int i = 0; i < 31; ++i) {
        unsigned __int128 rem10 = rem * 10;
        int d = (int)(rem10 >> 120);
        digits[i] = d;
        rem = rem10 - (unsigned __int128)d * (unsigned __int128)ONE_M;
    }
    if (digits[30] >= 5) {
        int i = 29;
        while (i >= 0 && digits[i] == 9) {
            digits[i] = 0;
            --i;
        }
        if (i >= 0) {
            digits[i] += 1;
        } else {
            ++int_part;
        }
    }
    std::string s = int128_to_string(int_part);
    s.push_back('.');
    for (int i = 0; i < 30; ++i) {
        s.push_back(static_cast<char>('0' + digits[i]));
    }
    return s;
}

static std::string format_ratio(const Fp& numer, const Fp& denom, int decimals) {
    unsigned __int128 num = (unsigned __int128)numer.m;
    unsigned __int128 den = (unsigned __int128)denom.m;
    unsigned __int128 int_part = num / den;
    unsigned __int128 rem = num % den;
    std::vector<int> digits(static_cast<size_t>(decimals) + 1);
    for (int i = 0; i <= decimals; ++i) {
        unsigned __int128 rem10 = rem * 10;
        int d = (int)(rem10 / den);
        digits[static_cast<size_t>(i)] = d;
        rem = rem10 % den;
    }
    if (digits[static_cast<size_t>(decimals)] >= 5) {
        int i = decimals - 1;
        while (i >= 0 && digits[static_cast<size_t>(i)] == 9) {
            digits[static_cast<size_t>(i)] = 0;
            --i;
        }
        if (i >= 0) {
            digits[static_cast<size_t>(i)] += 1;
        } else {
            ++int_part;
        }
    }
    std::string s = int128_to_string((__int128)int_part);
    s.push_back('.');
    for (int i = 0; i < decimals; ++i) {
        s.push_back(static_cast<char>('0' + digits[static_cast<size_t>(i)]));
    }
    return s;
}

static long double int128_to_ld(__int128 v) {
    bool neg = v < 0;
    unsigned __int128 mag = neg ? (unsigned __int128)(-v) : (unsigned __int128)v;
    uint64_t hi = (uint64_t)(mag >> 64);
    uint64_t lo = (uint64_t)mag;
    long double ld = (long double)hi * ldexpl(1.0L, 64) + (long double)lo;
    if (neg) {
        ld = -ld;
    }
    return ld;
}

static long double fp_to_ld(const Fp& v) {
    return int128_to_ld(v.m) / ldexpl(1.0L, 120);
}

int main() {
    std::vector<Fp> a;
    a.reserve(17);
    a.push_back(Fp{ONE_M}); // a(1) = 1
    Fp lo2 = fp_from_fraction((__int128)3, (__int128)2);       // 1.5
    Fp hi2 = fp_from_fraction((__int128)155, (__int128)100);  // 1.55
    a.push_back(bisect(4, lo2, hi2, 100)); // a(2)
    for (int n = 3; n <= 16; ++n) {
        Fp a_prev = a[static_cast<size_t>(n - 2)];
        Fp a_prev2 = a[static_cast<size_t>(n - 3)];
        Fp diff_prev = fp_sub(a_prev, a_prev2);
        a.push_back(find_next(n, a_prev, diff_prev));
    }

    {
        std::ofstream out("steps.csv");
        out << "n,a,delta\n";
        for (int n = 1; n <= 10; ++n) {
            out << n << ',' << format_fp_30(a[static_cast<size_t>(n - 1)]) << ',';
            if (n <= 2) {
                out << '0';
            } else {
                Fp num = fp_sub(a[static_cast<size_t>(n - 2)], a[static_cast<size_t>(n - 3)]);
                Fp den = fp_sub(a[static_cast<size_t>(n - 1)], a[static_cast<size_t>(n - 2)]);
                out << format_ratio(num, den, 20);
            }
            out << '\n';
        }
    }

    long double a16_ld = fp_to_ld(a[15]);
    auto delta_ld = [&](int n) -> long double {
        __int128 num_m = a[static_cast<size_t>(n - 2)].m - a[static_cast<size_t>(n - 3)].m;
        __int128 den_m = a[static_cast<size_t>(n - 1)].m - a[static_cast<size_t>(n - 2)].m;
        return int128_to_ld(num_m) / int128_to_ld(den_m);
    };
    long double d14 = delta_ld(14);
    long double d15 = delta_ld(15);
    long double d16 = delta_ld(16);
    long double delta_limit = d16;
    long double diff15 = d15 - d14;
    long double diff16 = d16 - d15;
    if (diff15 != 0.0L) {
        long double q = diff16 / diff15;
        if (q > 0.0L && q < 0.9L) {
            delta_limit = d16 + diff16 * q / (1.0L - q);
        }
    }
    __int128 diff16_m = a[15].m - a[14].m;
    long double diff16_ld = int128_to_ld(diff16_m) / ldexpl(1.0L, 120);
    long double limit = a16_ld + diff16_ld / (delta_limit - 1.0L);
    {
        std::ofstream out("results.json");
        out << "{\"delta\": " << std::fixed << std::setprecision(15) << delta_limit
            << ", \"limit\": " << limit << "}\n";
    }
    return 0;
}
