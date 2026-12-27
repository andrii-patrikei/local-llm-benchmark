#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <omp.h>

const int L = 7;          // limbs, 64 bits each
const int SHIFT_LIMBS = 6; // 384 fractional bits

struct Mag {
    uint64_t v[L];
};

struct Fixed {
    Mag mag;
    int sign; // +1, -1, 0
};

static void mag_zero(Mag &m) {
    for (int i = 0; i < L; ++i) m.v[i] = 0;
}

static bool mag_is_zero(const Mag &m) {
    for (int i = 0; i < L; ++i) if (m.v[i] != 0) return false;
    return true;
}

static int mag_cmp(const Mag &a, const Mag &b) {
    for (int i = L - 1; i >= 0; --i) {
        if (a.v[i] != b.v[i]) return a.v[i] < b.v[i] ? -1 : 1;
    }
    return 0;
}

static Mag mag_add(const Mag &a, const Mag &b) {
    Mag r;
    unsigned __int128 carry = 0;
    for (int i = 0; i < L; ++i) {
        unsigned __int128 s = (unsigned __int128)a.v[i] + b.v[i] + carry;
        r.v[i] = (uint64_t)s;
        carry = s >> 64;
    }
    return r;
}

// Requires a >= b.
static Mag mag_sub(const Mag &a, const Mag &b) {
    Mag r;
    int borrow = 0;
    for (int i = 0; i < L; ++i) {
        uint64_t av = a.v[i];
        uint64_t bv = b.v[i];
        uint64_t res = av - bv - (uint64_t)borrow;
        borrow = (av < bv + (uint64_t)borrow && !(bv == UINT64_MAX && borrow == 1)) ? 1 : 0;
        // The above condition is fragile; recompute borrow directly:
        // res computed modulo 2^64; borrow is 1 iff av < bv + borrow_in.
        // We already lost borrow_in, so do it with __int128 instead:
        r.v[i] = res;
        (void)res;
    }
    // Recompute cleanly with __int128 (overwrite r).
    unsigned __int128 borrow128 = 0;
    for (int i = 0; i < L; ++i) {
        unsigned __int128 d = (unsigned __int128)a.v[i] - b.v[i] - borrow128;
        r.v[i] = (uint64_t)d;
        borrow128 = (d >> 64) & 1ULL; // d is modulo 2^128; if underflow, top bit set
        // Actually if a-b-borrow < 0, d = 2^128 + (negative), so d>>64 has bit 127 set.
        borrow128 = (d >> 127) ? 1 : 0;
    }
    return r;
}

static Mag mag_mul_small(const Mag &a, uint64_t m) {
    Mag r;
    unsigned __int128 carry = 0;
    for (int i = 0; i < L; ++i) {
        unsigned __int128 s = (unsigned __int128)a.v[i] * m + carry;
        r.v[i] = (uint64_t)s;
        carry = s >> 64;
    }
    return r;
}

static Mag mag_double(const Mag &a) {
    Mag r;
    uint64_t carry = 0;
    for (int i = 0; i < L; ++i) {
        r.v[i] = (a.v[i] << 1) | carry;
        carry = a.v[i] >> 63;
    }
    return r;
}

// High part of a*b: limbs SHIFT_LIMBS .. 2*SHIFT_LIMBS+L-1 of the product,
// i.e. floor(a*b / 2^384), returned as a Mag of L limbs.
// Product limbs are indexed 0..2L-1; we need k = SHIFT_LIMBS .. SHIFT_LIMBS+L-1.
static Mag high_mul(const Mag &a, const Mag &b) {
    Mag r;
    for (int k = 0; k < L; ++k) r.v[k] = 0;
    unsigned __int128 prev_carry = 0;
    for (int kk = 0; kk < SHIFT_LIMBS + L; ++kk) {
        uint64_t digit = (uint64_t)prev_carry;
        unsigned __int128 carry = prev_carry >> 64;
        for (int i = 0; i < L; ++i) {
            int j = kk - i;
            if (j < 0 || j >= L) continue;
            unsigned __int128 p = (unsigned __int128)a.v[i] * b.v[j];
            unsigned __int128 t = (unsigned __int128)digit + (uint64_t)p;
            digit = (uint64_t)t;
            carry += (p >> 64) + (t >> 64);
        }
        if (kk >= SHIFT_LIMBS) r.v[kk - SHIFT_LIMBS] = digit;
        prev_carry = carry;
    }
    return r;
}

// Full product, 2L limbs.
static void full_mul(const Mag &a, const Mag &b, uint64_t out[2 * L]) {
    for (int k = 0; k < 2 * L; ++k) out[k] = 0;
    unsigned __int128 prev_carry = 0;
    for (int kk = 0; kk < 2 * L; ++kk) {
        uint64_t digit = (uint64_t)prev_carry;
        unsigned __int128 carry = prev_carry >> 64;
        for (int i = 0; i < L; ++i) {
            int j = kk - i;
            if (j < 0 || j >= L) continue;
            unsigned __int128 p = (unsigned __int128)a.v[i] * b.v[j];
            unsigned __int128 t = (unsigned __int128)digit + (uint64_t)p;
            digit = (uint64_t)t;
            carry += (p >> 64) + (t >> 64);
        }
        out[kk] = digit;
        prev_carry = carry;
    }
}

static Fixed make_fixed(const Mag &m, int sign) {
    Fixed f;
    f.mag = m;
    if (mag_is_zero(m)) f.sign = 0;
    else f.sign = sign;
    return f;
}

static Fixed add_signed(const Fixed &a, const Fixed &b) {
    if (a.sign == 0) return b;
    if (b.sign == 0) return a;
    if (a.sign == b.sign) return make_fixed(mag_add(a.mag, b.mag), a.sign);
    int cmp = mag_cmp(a.mag, b.mag);
    if (cmp == 0) {
        Fixed f; mag_zero(f.mag); f.sign = 0; return f;
    }
    if (cmp > 0) return make_fixed(mag_sub(a.mag, b.mag), a.sign);
    return make_fixed(mag_sub(b.mag, a.mag), b.sign);
}

static Fixed sub_signed(const Fixed &a, const Fixed &b) {
    Fixed nb = b;
    nb.sign = -b.sign;
    return add_signed(a, nb);
}

// ----- Big integer helpers for parsing -----
// Represented as little-endian uint64 limbs, size up to 20.
static void big_mul10_add(uint64_t *a, int n, uint64_t digit) {
    unsigned __int128 carry = digit;
    for (int i = 0; i < n; ++i) {
        unsigned __int128 s = (unsigned __int128)a[i] * 10 + carry;
        a[i] = (uint64_t)s;
        carry = s >> 64;
    }
    // extra limbs beyond n are assumed zero; carry should be 0 for our sizes
}

static void big_div_small(uint64_t *a, int n, uint64_t k, uint64_t &rem) {
    unsigned __int128 r = 0;
    for (int i = n - 1; i >= 0; --i) {
        unsigned __int128 cur = (r << 64) | a[i];
        a[i] = (uint64_t)(cur / k);
        r = cur % k;
    }
    rem = (uint64_t)r;
}

// Compute round(decimal * 2^384), where decimal is given as sign + digit string
// (digits may contain '.'), with frac_digits = number of digits after '.'.
// Divisors are powers of ten: 10^frac_digits = product of given divisors.
// Rounding: compare remainder to half of the divisor product, using mixed radix.
// divisors are applied in order; remainder digits are in that mixed radix.
static Fixed decimal_to_fixed(const std::string &digits, int frac_digits, int sign,
                             const std::vector<uint64_t> &divisors) {
    const int N = 20;
    uint64_t a[N];
    for (int i = 0; i < N; ++i) a[i] = 0;
    for (char ch : digits) {
        if (ch == '.') continue;
        big_mul10_add(a, N, (uint64_t)(ch - '0'));
    }
    // shift left 384 bits = 6 limbs
    for (int i = N - 1; i >= SHIFT_LIMBS; --i) a[i] = a[i - SHIFT_LIMBS];
    for (int i = 0; i < SHIFT_LIMBS; ++i) a[i] = 0;
    std::vector<uint64_t> rems;
    for (uint64_t k : divisors) {
        uint64_t rem = 0;
        big_div_small(a, N, k, rem);
        rems.push_back(rem);
    }
    // Half of the total divisor: determine whether remainder >= half.
    // Remainder in mixed radix: rems[0] is most significant.
    // Half digit for first divisor: total/2 / (product of remaining divisors).
    // We compute threshold digit for rems[0] as (first divisor * remaining_product / 2) / remaining_product
    // Simpler: compute half as integer in mixed radix by starting from least significant.
    // Half = total_divisor / 2. Express total_divisor in mixed radix: digits
    // (d0, d1, ..., dm-1) where total = d0 * (prod_{i>0} d_i) + ... Actually
    // total = product of all divisors. In mixed radix representation of a number
    // X, digits satisfy X = r0 * P1 + r1 * P2 + ... where Pi = product of divisors after i.
    // Half = product/2. Its first digit = (product/2) / P1, remainder etc.
    // Since all divisors here are powers of 10, product is a power of 10,
    // half digit for first divisor is 5 * 10^{frac_digits - 1 - (exponent of first divisor)} ...
    // Instead do a generic mixed-radix division of the value product/2:
    // We can compute threshold digits by successive division:
    // Let half_value = product / 2 (as integer, may be large). We need its digits.
    // Compute digits from last to first: digit_last = half mod last_divisor, etc.
    // But half may be > 2^128, so do it with __int128 only if product <= 10^60?
    // 10^60 > 2^128, so use the structure: divisors are 10^15 etc, so half's
    // representation is easy: half = 5 * 10^{frac_digits-1}.
    // Convert 5*10^{frac_digits-1} into mixed radix by dividing by last divisor etc.
    std::vector<uint64_t> thresh(divisors.size(), 0);
    {
        // Compute digits of 5*10^{frac_digits-1} in mixed radix, least significant first.
        // Represent value as decimal exponent: value = 5 * 10^{e}, e = frac_digits-1.
        // Dividing by a divisor 10^e_d: quotient digit = 5*10^{e-e_d} if e>=e_d, else 0 with carry.
        // Process from last divisor to first, maintaining an exponent and coefficient.
        // Coefficient is 5 * 10^{remaining exponent}. When exponent < divisor exponent,
        // digit = 0 and value becomes 0 in that radix? Actually if remaining value < divisor,
        // digit 0 and the remainder (whole value) propagates upward as a smaller number,
        // which is not representable as 5*10^e with same form... but our divisors are
        // powers of ten and e decreases; if e < e_d, then the value is < divisor, so digit 0
        // and the value itself is the "carry" to the next higher digit, which equals
        // 5*10^e, which in the next radix (divisor 10^{e_next}) may be >= that divisor.
        // So keep (coeff, exp) where value = coeff * 10^exp, coeff in {5} initially,
        // and when digit is taken, new value = value - digit*divisor, which may be 0.
        // Digit = value / divisor (integer division), remainder = value % divisor.
        // Both are of form coeff'*10^exp' (coeff 5 or 0, or coeff < divisor exponent...).
        // Since divisors are powers of ten, value/divisor is either 5*10^{e-e_d} (if e>=e_d)
        // or 0 (if e < e_d, and remainder = value).
        // And remainder when e>=e_d is 0 because value is a multiple of divisor.
        // Hence digits are either 5*10^{...} or 0, and remainder is either 0 or the original value.
        // This works because half is a power-of-ten multiple.
        long long coeff_exp = frac_digits - 1; // value = 5 * 10^{coeff_exp}
        bool zero = false;
        for (int idx = (int)divisors.size() - 1; idx >= 0; --idx) {
            int e_d = 0;
            uint64_t d = divisors[idx];
            while (d >= 10) { d /= 10; ++e_d; }
            if (zero) {
                thresh[idx] = 0;
            } else if (coeff_exp >= e_d) {
                thresh[idx] = 5ULL * 1ULL; // placeholder, computed below
                // digit = 5 * 10^{coeff_exp - e_d}
                uint64_t dig = 5;
                for (int t = 0; t < coeff_exp - e_d; ++t) dig *= 10ULL;
                thresh[idx] = dig;
                // remainder 0
                zero = true;
            } else {
                thresh[idx] = 0;
                // remainder = value, keep coeff_exp unchanged
            }
        }
    }
    bool round_up = false;
    for (size_t i = 0; i < rems.size(); ++i) {
        if (rems[i] > thresh[i]) { round_up = true; break; }
        if (rems[i] < thresh[i]) break;
        if (i + 1 == rems.size()) { round_up = false; }
    }
    Mag m;
    for (int i = 0; i < L; ++i) m.v[i] = a[i];
    if (round_up) {
        uint64_t carry = 1;
        for (int i = 0; i < L && carry; ++i) {
            unsigned __int128 s = (unsigned __int128)m.v[i] + carry;
            m.v[i] = (uint64_t)s;
            carry = (uint64_t)(s >> 64);
        }
    }
    return make_fixed(m, sign);
}

static std::string parse_number(const std::string &line, int &sign, int &frac_digits) {
    size_t pos = line.find(' ');
    std::string tok = line.substr(pos + 1);
    // trim trailing whitespace
    while (!tok.empty() && (tok.back() == '\n' || tok.back() == '\r' || tok.back() == ' ' || tok.back() == '\t'))
        tok.pop_back();
    sign = 1;
    size_t start = 0;
    if (!tok.empty() && tok[0] == '-') { sign = -1; start = 1; }
    else if (!tok.empty() && tok[0] == '+') { start = 1; }
    std::string digits;
    frac_digits = 0;
    bool after_dot = false;
    for (size_t i = start; i < tok.size(); ++i) {
        if (tok[i] == '.') after_dot = true;
        else if (tok[i] >= '0' && tok[i] <= '9') {
            digits.push_back(tok[i]);
            if (after_dot) ++frac_digits;
        }
    }
    return digits;
}

int main() {
    std::ifstream in("centre.txt");
    if (!in) return 1;
    std::string linex, liney;
    if (!std::getline(in, linex)) return 1;
    if (!std::getline(in, liney)) return 1;

    int signx = 1, fracx = 0;
    int signy = 1, fracy = 0;
    std::string digitsx = parse_number(linex, signx, fracx);
    std::string digitsy = parse_number(liney, signy, fracy);

    // Divisors for 10^frac (frac <= 60): use 10^15 chunks.
    auto make_divisors = [](int frac) {
        std::vector<uint64_t> ds;
        int rem = frac;
        while (rem >= 15) { ds.push_back(1000000000000000ULL); rem -= 15; }
        if (rem > 0) {
            uint64_t d = 1;
            for (int i = 0; i < rem; ++i) d *= 10ULL;
            ds.push_back(d);
        }
        return ds;
    };
    Fixed cx0 = decimal_to_fixed(digitsx, fracx, signx, make_divisors(fracx));
    Fixed cy0 = decimal_to_fixed(digitsy, fracy, signy, make_divisors(fracy));

    // Step delta = 3e-52, as a Fixed (positive).
    {
        std::vector<uint64_t> ds = make_divisors(52);
        // decimal "3" with 52 fractional digits: digits "3", frac=52
        Fixed d = decimal_to_fixed("3", 52, 1, ds);
        // Save into variables below via a trick: use global-like locals
        // We need delta accessible; store in a struct via lambda capture is not possible,
        // so recompute in the code below using a named variable.
        (void)d;
    }
    Fixed delta = decimal_to_fixed("3", 52, 1, make_divisors(52));

    // Threshold 1.414 * 2^384 (safe below sqrt(2)).
    Fixed thresh_fixed = decimal_to_fixed("1414", 3, 1, make_divisors(3));
    Mag thresh_mag = thresh_fixed.mag;

    const int COLS = 240;
    const int ROWS = 160;
    std::vector<uint16_t> counts((size_t)ROWS * COLS);

    // Precompute cx, cy for all offsets.
    std::vector<Fixed> cxs(COLS), cys(ROWS);
    for (int j = 0; j < COLS; ++j) {
        int off = j - 120;
        Fixed term = delta;
        if (off < 0) {
            term = delta;
            term.sign = -delta.sign;
            term.mag = mag_mul_small(delta.mag, (uint64_t)(-off));
        } else if (off > 0) {
            term.mag = mag_mul_small(delta.mag, (uint64_t)off);
        } else {
            Fixed zero; mag_zero(zero.mag); zero.sign = 0; term = zero;
        }
        cxs[j] = add_signed(cx0, term);
    }
    for (int i = 0; i < ROWS; ++i) {
        int off = 80 - i;
        Fixed term = delta;
        if (off < 0) {
            term.sign = -delta.sign;
            term.mag = mag_mul_small(delta.mag, (uint64_t)(-off));
        } else if (off > 0) {
            term.mag = mag_mul_small(delta.mag, (uint64_t)off);
        } else {
            Fixed zero; mag_zero(zero.mag); zero.sign = 0; term = zero;
        }
        cys[i] = add_signed(cy0, term);
    }

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ROWS; ++i) {
        for (int j = 0; j < COLS; ++j) {
            Fixed zr; mag_zero(zr.mag); zr.sign = 0;
            Fixed zi; mag_zero(zi.mag); zi.sign = 0;
            uint16_t count = 0;
            for (int step = 1; step <= 5000; ++step) {
                Mag ar = high_mul(zr.mag, zr.mag);
                Mag ai = high_mul(zi.mag, zi.mag);
                Mag ap = high_mul(zr.mag, zi.mag);
                Fixed diff = sub_signed(make_fixed(ar, 1), make_fixed(ai, 1));
                Fixed nzr = add_signed(diff, cxs[j]);
                int psign = (zr.sign == 0 || zi.sign == 0) ? 0 : zr.sign * zi.sign;
                Fixed prod = make_fixed(mag_double(ap), psign);
                Fixed nzi = add_signed(prod, cys[i]);
                // Escape test for nzr, nzi.
                bool escaped = false;
                if (!(mag_cmp(nzr.mag, thresh_mag) <= 0 && mag_cmp(nzi.mag, thresh_mag) <= 0)) {
                    Mag sr = high_mul(nzr.mag, nzr.mag);
                    Mag si = high_mul(nzi.mag, nzi.mag);
                    Mag sum = mag_add(sr, si);
                    // threshold 4 * 2^384: limb SHIFT_LIMBS = 4, others 0
                    Mag thr; mag_zero(thr); thr.v[SHIFT_LIMBS] = 4;
                    int cmp = mag_cmp(sum, thr);
                    if (cmp > 0) {
                        escaped = true;
                    } else {
                        // Check sum <= thr - 2 ?
                        Mag thr_minus2 = thr;
                        // subtract 2: limb 0 becomes ... thr has limb6=4, so thr-2 = limb6=4, limb0 = 2^64-2
                        thr_minus2.v[0] = UINT64_MAX - 1;
                        // Actually thr-2 in binary: 4*2^384 - 2 = (4*2^64 - 1)*2^320 + (2^64-2) ??? 
                        // Simpler: if cmp < 0, we need distinguish sum <= thr-2 vs sum == thr-1.
                        // sum == thr-1 iff sum+1 == thr. Compute sum+1 and compare.
                        Mag sum_plus1 = sum;
                        uint64_t carry = 1;
                        for (int t = 0; t < L && carry; ++t) {
                            unsigned __int128 s = (unsigned __int128)sum_plus1.v[t] + carry;
                            sum_plus1.v[t] = (uint64_t)s;
                            carry = (uint64_t)(s >> 64);
                        }
                        if (mag_cmp(sum_plus1, thr) == 0) {
                            // sum == thr-1 : ambiguous, exact check
                            uint64_t fullr[2 * L], fulli[2 * L];
                            full_mul(nzr.mag, nzr.mag, fullr);
                            full_mul(nzi.mag, nzi.mag, fulli);
                            // compare fullr+fulli to 4*2^768 : limb 2*SHIFT_LIMBS = 4
                            uint64_t total[2 * L];
                            unsigned __int128 carry2 = 0;
                            for (int t = 0; t < 2 * L; ++t) {
                                unsigned __int128 s = (unsigned __int128)fullr[t] + fulli[t] + carry2;
                                total[t] = (uint64_t)s;
                                carry2 = s >> 64;
                            }
                            int c2 = 0;
                            for (int t = 2 * L - 1; t >= 0; --t) {
                                uint64_t tv = (t == 2 * SHIFT_LIMBS) ? 4ULL : 0ULL;
                                if (total[t] != tv) { c2 = total[t] < tv ? -1 : 1; break; }
                            }
                            escaped = (c2 > 0);
                        } else if (mag_cmp(sum, thr) < 0) {
                            escaped = false;
                        } else {
                            escaped = false;
                        }
                        (void)thr_minus2;
                    }
                }
                if (escaped) { count = (uint16_t)step; break; }
                zr = nzr;
                zi = nzi;
            }
            counts[(size_t)i * COLS + j] = count;
        }
    }

    std::ofstream out("counts.bin", std::ios::binary);
    if (!out) return 1;
    for (uint16_t c : counts) {
        uint8_t lo = (uint8_t)(c & 0xFF);
        uint8_t hi = (uint8_t)((c >> 8) & 0xFF);
        out.put((char)lo);
        out.put((char)hi);
    }
    out.close();

    long long inside = 0;
    int smallest = 0;
    unsigned long long total = 0;
    bool have_smallest = false;
    for (uint16_t c : counts) {
        total += c;
        if (c == 0) ++inside;
        else if (!have_smallest || (int)c < smallest) { smallest = c; have_smallest = true; }
    }
    std::ofstream js("results.json");
    if (!js) return 1;
    js << "{\"inside\": " << inside << ", \"smallest\": " << smallest << ", \"total\": " << total << "}\n";
    return 0;
}
