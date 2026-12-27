#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr int kScale = 160;
constexpr int kScaleLimb = kScale / 64;
constexpr int kScaleBit = kScale % 64;

using U3 = std::array<std::uint64_t, 3>;
using U6 = std::array<std::uint64_t, 6>;

U3 zero_u3() {
    U3 v{};
    v.fill(0);
    return v;
}

bool is_zero(const U3& a) {
    return a[0] == 0 && a[1] == 0 && a[2] == 0;
}

int cmp3(const U3& a, const U3& b) {
    for (int i = 2; i >= 0; --i) {
        if (a[i] != b[i]) {
            return a[i] < b[i] ? -1 : 1;
        }
    }
    return 0;
}

U3 add3(const U3& a, const U3& b) {
    U3 res{};
    unsigned __int128 carry = 0;
    for (int i = 0; i < 3; ++i) {
        unsigned __int128 s = (unsigned __int128)a[i] + b[i] + carry;
        res[i] = (std::uint64_t)s;
        carry = s >> 64;
    }
    return res;
}

// Requires a >= b.
U3 sub3(const U3& a, const U3& b) {
    U3 res{};
    std::uint64_t borrow = 0;
    for (int i = 0; i < 3; ++i) {
        __int128 s = (__int128)a[i] - (__int128)b[i] - (__int128)borrow;
        if (s < 0) {
            s += (__int128)1 << 64;
            borrow = 1;
        } else {
            borrow = 0;
        }
        res[i] = (std::uint64_t)s;
    }
    return res;
}

U3 shift_right3(const U3& a, int k) {
    U3 res{};
    res.fill(0);
    int limb_shift = k / 64;
    int bit_shift = k % 64;
    for (int i = 0; i < 3; ++i) {
        int src = i + limb_shift;
        if (src >= 3) {
            continue;
        }
        std::uint64_t val = a[src] >> bit_shift;
        if (bit_shift != 0 && src + 1 < 3) {
            val |= a[src + 1] << (64 - bit_shift);
        }
        res[i] = val;
    }
    return res;
}

U3 shift_right_u6(const U6& a, int k) {
    U3 res{};
    res.fill(0);
    int limb_shift = k / 64;
    int bit_shift = k % 64;
    for (int i = 0; i < 3; ++i) {
        int src = i + limb_shift;
        if (src >= 6) {
            continue;
        }
        std::uint64_t val = a[src] >> bit_shift;
        if (bit_shift != 0 && src + 1 < 6) {
            val |= a[src + 1] << (64 - bit_shift);
        }
        res[i] = val;
    }
    return res;
}

U6 mul6(const U3& a, const U3& b) {
    U6 res{};
    res.fill(0);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            unsigned __int128 prod = (unsigned __int128)a[i] * b[j];
            unsigned __int128 carry = prod;
            int pos = i + j;
            while (carry != 0) {
                unsigned __int128 s = (unsigned __int128)res[pos] + (std::uint64_t)carry;
                res[pos] = (std::uint64_t)s;
                carry = (s >> 64) + (carry >> 64);
                ++pos;
            }
        }
    }
    return res;
}

// Fixed-point multiplication: result = (a * b) >> kScale, truncated.
U3 mul_shift(const U3& a, const U3& b) {
    U6 p = mul6(a, b);
    return shift_right_u6(p, kScale);
}

U3 one_mag() {
    U3 v{};
    v.fill(0);
    v[kScaleLimb] = std::uint64_t{1} << kScaleBit;
    return v;
}

U3 mul_small(const U3& a, unsigned long long m) {
    U3 res{};
    unsigned __int128 carry = 0;
    for (int i = 0; i < 3; ++i) {
        unsigned __int128 s = (unsigned __int128)a[i] * m + carry;
        res[i] = (std::uint64_t)s;
        carry = s >> 64;
    }
    return res;
}

struct DivSmallResult {
    U3 q;
    unsigned long long r;
};

DivSmallResult div_small(const U3& a, unsigned long long d) {
    DivSmallResult out{};
    out.q.fill(0);
    out.r = 0;
    unsigned __int128 rem = 0;
    for (int i = 2; i >= 0; --i) {
        unsigned __int128 cur = (rem << 64) + a[i];
        out.q[i] = (std::uint64_t)(cur / d);
        rem = cur % d;
    }
    out.r = (unsigned long long)rem;
    return out;
}

U3 lower_bits(const U3& a, int k) {
    U3 res{};
    res.fill(0);
    int limb_shift = k / 64;
    int bit_shift = k % 64;
    for (int i = 0; i < limb_shift && i < 3; ++i) {
        res[i] = a[i];
    }
    if (limb_shift < 3) {
        if (bit_shift == 0) {
            res[limb_shift] = a[limb_shift];
        } else {
            res[limb_shift] = a[limb_shift] & ((std::uint64_t{1} << bit_shift) - 1ULL);
        }
    }
    return res;
}

std::string u3_to_string(const U3& a) {
    if (is_zero(a)) {
        return "0";
    }
    std::string digits;
    U3 cur = a;
    while (!is_zero(cur)) {
        DivSmallResult d = div_small(cur, 10ULL);
        digits.push_back(static_cast<char>('0' + static_cast<int>(d.r)));
        cur = d.q;
    }
    return std::string(digits.rbegin(), digits.rend());
}

// Sign of x_{2^n}(a) for a given in fixed-point magnitude.
int eval_sign(const U3& a_mag, int steps) {
    U3 one = one_mag();
    bool neg = false;
    U3 x_mag = zero_u3();
    for (int step = 0; step < steps; ++step) {
        U3 x2 = mul_shift(x_mag, x_mag);
        U3 x4 = mul_shift(x2, x2);
        U3 prod = mul_shift(a_mag, x4);
        if (cmp3(prod, one) <= 0) {
            neg = false;
            x_mag = sub3(one, prod);
        } else {
            neg = true;
            x_mag = sub3(prod, one);
        }
    }
    if (is_zero(x_mag)) {
        return 0;
    }
    return neg ? -1 : 1;
}

// Smallest root of F_n strictly after prev, found by scanning then bisection.
U3 find_next(int n, const U3& prev, const U3& prev_diff) {
    int steps = 1 << n;
    DivSmallResult step_div = div_small(prev_diff, 20ULL);
    U3 step = step_div.q;
    U3 cur = add3(prev, step);
    int cur_sign = eval_sign(cur, steps);
    if (cur_sign == 0) {
        return cur;
    }
    for (int scan = 0; scan < 10000; ++scan) {
        U3 nxt = add3(cur, step);
        int nxt_sign = eval_sign(nxt, steps);
        if (nxt_sign == 0) {
            return nxt;
        }
        if (cur_sign * nxt_sign < 0) {
            U3 lo = cur;
            U3 hi = nxt;
            int lo_sign = cur_sign;
            for (int iter = 0; iter < 110; ++iter) {
                U3 mid = shift_right3(add3(lo, hi), 1);
                if (cmp3(mid, lo) == 0 || cmp3(mid, hi) == 0) {
                    break;
                }
                int ms = eval_sign(mid, steps);
                if (ms == 0) {
                    lo = mid;
                    hi = mid;
                    break;
                }
                if (lo_sign * ms < 0) {
                    hi = mid;
                } else {
                    lo = mid;
                    lo_sign = ms;
                }
            }
            return lo;
        }
        cur = nxt;
        cur_sign = nxt_sign;
    }
    return cur;
}

std::string format_a(const U3& mag) {
    U3 ip = shift_right3(mag, kScale);
    std::string out = u3_to_string(ip);
    out.push_back('.');
    U3 frac = lower_bits(mag, kScale);
    for (int digit_index = 0; digit_index < 30; ++digit_index) {
        U3 scaled = mul_small(frac, 10ULL);
        U3 digit_u3 = shift_right3(scaled, kScale);
        unsigned long long digit = digit_u3[0];
        U3 digit_shifted{};
        digit_shifted.fill(0);
        digit_shifted[kScaleLimb] = (std::uint64_t)digit << kScaleBit;
        frac = sub3(scaled, digit_shifted);
        out.push_back(static_cast<char>('0' + static_cast<int>(digit)));
    }
    return out;
}

// Delta = d_prev / d_curr, printed with 15 decimal places.
std::string format_delta(const U3& d_prev, const U3& d_curr) {
    U3 rem = d_prev;
    long long int_part = 0;
    while (cmp3(rem, d_curr) >= 0) {
        rem = sub3(rem, d_curr);
        ++int_part;
    }
    std::string out = std::to_string(int_part);
    out.push_back('.');
    for (int digit_index = 0; digit_index < 15; ++digit_index) {
        rem = mul_small(rem, 10ULL);
        long long digit = 0;
        while (cmp3(rem, d_curr) >= 0) {
            rem = sub3(rem, d_curr);
            ++digit;
        }
        out.push_back(static_cast<char>('0' + static_cast<int>(digit)));
    }
    return out;
}

long double u3_to_long_double(const U3& mag) {
    long double v = (long double)mag[0]
        + (long double)mag[1] * ldexpl(1.0L, 64)
        + (long double)mag[2] * ldexpl(1.0L, 128);
    return v * ldexpl(1.0L, -kScale);
}

}  // namespace

int main() {
    const int kNmax = 16;
    std::vector<U3> aval(static_cast<std::size_t>(kNmax) + 1);
    aval[1] = one_mag();
    U3 prev_diff = one_mag();  // dummy step for n = 2: step = 1/20
    for (int n = 2; n <= kNmax; ++n) {
        aval[static_cast<std::size_t>(n)] =
            find_next(n, aval[static_cast<std::size_t>(n - 1)], prev_diff);
        prev_diff = sub3(aval[static_cast<std::size_t>(n)],
                         aval[static_cast<std::size_t>(n - 1)]);
    }

    {
        std::ofstream out("steps.csv");
        out << "n,a,delta\n";
        for (int n = 1; n <= 10; ++n) {
            out << n << ',' << format_a(aval[static_cast<std::size_t>(n)]) << ',';
            if (n <= 2) {
                out << "0\n";
            } else {
                U3 d_prev = sub3(aval[static_cast<std::size_t>(n - 1)],
                                 aval[static_cast<std::size_t>(n - 2)]);
                U3 d_curr = sub3(aval[static_cast<std::size_t>(n)],
                                 aval[static_cast<std::size_t>(n - 1)]);
                out << format_delta(d_prev, d_curr) << '\n';
            }
        }
    }

    // Differences as long doubles (differences are formed exactly first).
    std::vector<long double> diff(static_cast<std::size_t>(kNmax) + 1, 0.0L);
    for (int n = 2; n <= kNmax; ++n) {
        diff[static_cast<std::size_t>(n)] = u3_to_long_double(
            sub3(aval[static_cast<std::size_t>(n)],
                 aval[static_cast<std::size_t>(n - 1)]));
    }
    long double a_last = u3_to_long_double(aval[static_cast<std::size_t>(kNmax)]);
    long double r_last = diff[static_cast<std::size_t>(kNmax)] /
        diff[static_cast<std::size_t>(kNmax - 1)];
    long double limit_a = a_last + diff[static_cast<std::size_t>(kNmax)] *
        r_last / (1.0L - r_last);

    long double delta_last = diff[static_cast<std::size_t>(kNmax - 1)] /
        diff[static_cast<std::size_t>(kNmax)];
    long double delta_prev = diff[static_cast<std::size_t>(kNmax - 2)] /
        diff[static_cast<std::size_t>(kNmax - 1)];
    long double delta_prev2 = diff[static_cast<std::size_t>(kNmax - 3)] /
        diff[static_cast<std::size_t>(kNmax - 2)];
    long double delta_limit = delta_last;
    long double denom = delta_prev - delta_prev2;
    if (denom != 0.0L) {
        long double q = (delta_last - delta_prev) / denom;
        if (q > 0.0L && q < 0.9L) {
            delta_limit = delta_last +
                (delta_last - delta_prev) * q / (1.0L - q);
        }
    }

    {
        std::ofstream out("results.json");
        out << "{\"delta\": " << std::fixed << std::setprecision(15)
            << delta_limit << ", \"limit\": " << std::fixed
            << std::setprecision(15) << limit_a << "}\n";
    }
    return 0;
}
