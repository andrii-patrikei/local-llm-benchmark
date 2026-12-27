#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr int kLimbs = 5;
constexpr int kProdLimbs = 10;
constexpr int kCols = 240;
constexpr int kRows = 160;
constexpr int kMaxIter = 5000;

using Mag = std::array<std::uint64_t, kLimbs>;

struct Fixed {
    bool neg = false;
    Mag mag{};
};

inline int cmp_mag_n(const std::uint64_t* a, const std::uint64_t* b, int n) {
    for (int i = n - 1; i >= 0; --i) {
        if (a[i] < b[i]) return -1;
        if (a[i] > b[i]) return 1;
    }
    return 0;
}

inline void add_mag_n(const std::uint64_t* a, const std::uint64_t* b,
                      std::uint64_t* out, int n) {
    __uint128_t carry = 0;
    for (int i = 0; i < n; ++i) {
        __uint128_t cur = (__uint128_t)a[i] + (__uint128_t)b[i] + carry;
        out[i] = (std::uint64_t)cur;
        carry = cur >> 64;
    }
}

inline void sub_mag_n(const std::uint64_t* a, const std::uint64_t* b,
                      std::uint64_t* out, int n) {
    std::uint64_t borrow = 0;
    for (int i = 0; i < n; ++i) {
        __uint128_t sub = (__uint128_t)b[i] + borrow;
        __uint128_t cur = (__uint128_t)a[i] - sub;
        out[i] = (std::uint64_t)cur;
        borrow = ((__uint128_t)a[i] < sub) ? 1 : 0;
    }
}

inline void add_signed(const bool neg_a, const Mag& a, const bool neg_b,
                       const Mag& b, bool& neg_out, Mag& out) {
    if (neg_a == neg_b) {
        add_mag_n(a.data(), b.data(), out.data(), kLimbs);
        neg_out = neg_a;
    } else {
        int c = cmp_mag_n(a.data(), b.data(), kLimbs);
        if (c == 0) {
            out.fill(0);
            neg_out = false;
        } else if (c > 0) {
            sub_mag_n(a.data(), b.data(), out.data(), kLimbs);
            neg_out = neg_a;
        } else {
            sub_mag_n(b.data(), a.data(), out.data(), kLimbs);
            neg_out = neg_b;
        }
    }
    bool is_zero = true;
    for (std::uint64_t v : out) {
        if (v != 0) {
            is_zero = false;
            break;
        }
    }
    if (is_zero) neg_out = false;
}

inline void mul_mag(const Mag& a, const Mag& b, std::uint64_t out[kProdLimbs]) {
    for (int i = 0; i < kProdLimbs; ++i) out[i] = 0;
    for (int i = 0; i < kLimbs; ++i) {
        std::uint64_t carry = 0;
        for (int j = 0; j < kLimbs; ++j) {
            __uint128_t cur = (__uint128_t)out[i + j] +
                              (__uint128_t)a[i] * (__uint128_t)b[j] + carry;
            out[i + j] = (std::uint64_t)cur;
            carry = (std::uint64_t)(cur >> 64);
        }
        int p = i + kLimbs;
        while (carry != 0 && p < kProdLimbs) {
            __uint128_t cur = (__uint128_t)out[p] + carry;
            out[p] = (std::uint64_t)cur;
            carry = (std::uint64_t)(cur >> 64);
            ++p;
        }
    }
}

// Big integers, little-endian base 2^64.
using BigVec = std::vector<std::uint64_t>;

void trim_big(BigVec& a) {
    while (a.size() > 1 && a.back() == 0) a.pop_back();
}

bool big_is_zero(const BigVec& a) {
    return a.size() == 1 && a[0] == 0;
}

void mul_small_big(BigVec& a, std::uint64_t m) {
    __uint128_t carry = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        __uint128_t cur = (__uint128_t)a[i] * m + carry;
        a[i] = (std::uint64_t)cur;
        carry = cur >> 64;
    }
    while (carry != 0) {
        a.push_back((std::uint64_t)carry);
        carry >>= 64;
    }
    trim_big(a);
}

void mul_pow10_big(BigVec& a, int k) {
    for (int i = 0; i < k; ++i) mul_small_big(a, 10);
}

void add_small_big(BigVec& a, std::uint64_t v) {
    __uint128_t carry = v;
    std::size_t i = 0;
    while (carry != 0) {
        if (i >= a.size()) a.push_back(0);
        __uint128_t cur = (__uint128_t)a[i] + carry;
        a[i] = (std::uint64_t)cur;
        carry = cur >> 64;
        ++i;
    }
    trim_big(a);
}

void shift_left_1_big(BigVec& a) {
    std::uint64_t carry = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        std::uint64_t new_carry = a[i] >> 63;
        a[i] = (a[i] << 1) | carry;
        carry = new_carry;
    }
    if (carry != 0) a.push_back(carry);
    trim_big(a);
}

int cmp_big(const BigVec& a, const BigVec& b) {
    if (a.size() != b.size()) return (a.size() < b.size()) ? -1 : 1;
    for (std::size_t i = a.size(); i > 0; --i) {
        if (a[i - 1] < b[i - 1]) return -1;
        if (a[i - 1] > b[i - 1]) return 1;
    }
    return 0;
}

void sub_big(BigVec& a, const BigVec& b) {
    std::uint64_t borrow = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        std::uint64_t bv = (i < b.size()) ? b[i] : 0;
        std::uint64_t av = a[i];
        __uint128_t sub = (__uint128_t)bv + borrow;
        __uint128_t cur = (__uint128_t)av - sub;
        a[i] = (std::uint64_t)cur;
        borrow = ((__uint128_t)av < sub) ? 1 : 0;
    }
    trim_big(a);
}

void add_big(const BigVec& a, const BigVec& b, BigVec& out) {
    std::size_t n = std::max(a.size(), b.size());
    out.assign(n + 1, 0);
    __uint128_t carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
        __uint128_t cur = (__uint128_t)(i < a.size() ? a[i] : 0) +
                          (__uint128_t)(i < b.size() ? b[i] : 0) + carry;
        out[i] = (std::uint64_t)cur;
        carry = cur >> 64;
    }
    out[n] = (std::uint64_t)carry;
    trim_big(out);
}

void div_big(const BigVec& dividend, const BigVec& divisor, BigVec& quotient,
             BigVec& remainder) {
    quotient.assign(dividend.size(), 0);
    remainder.assign(1, 0);
    int total_bits = (int)dividend.size() * 64;
    for (int bit = total_bits - 1; bit >= 0; --bit) {
        shift_left_1_big(remainder);
        int limb = bit / 64;
        int off = bit % 64;
        if (((dividend[limb] >> off) & 1ULL) != 0) add_small_big(remainder, 1);
        if (cmp_big(remainder, divisor) >= 0) {
            sub_big(remainder, divisor);
            quotient[limb] |= (1ULL << off);
        }
    }
    trim_big(quotient);
    trim_big(remainder);
}

struct DecimalVal {
    bool neg = false;
    BigVec mag{0};
    int frac_digits = 0;
};

DecimalVal parse_decimal(const std::string& s) {
    DecimalVal v;
    std::size_t pos = 0;
    if (pos < s.size() && (s[pos] == '-' || s[pos] == '+')) {
        v.neg = (s[pos] == '-');
        ++pos;
    }
    std::string digits;
    int frac = 0;
    bool seen_dot = false;
    for (; pos < s.size(); ++pos) {
        char ch = s[pos];
        if (ch == '.') {
            seen_dot = true;
            continue;
        }
        if (ch < '0' || ch > '9') continue;
        digits.push_back(ch);
        if (seen_dot) ++frac;
    }
    v.frac_digits = frac;
    BigVec mag{0};
    for (char ch : digits) {
        mul_small_big(mag, 10);
        add_small_big(mag, (std::uint64_t)(ch - '0'));
    }
    if (big_is_zero(mag)) v.neg = false;
    v.mag = mag;
    return v;
}

Fixed convert_to_fixed(const BigVec& mag, bool neg, int exponent) {
    BigVec divisor{1};
    for (int i = 0; i < exponent; ++i) mul_small_big(divisor, 10);
    BigVec dividend(mag.size() + 4, 0);
    for (std::size_t i = 0; i < mag.size(); ++i) dividend[i + 4] = mag[i];
    BigVec quotient;
    BigVec remainder;
    div_big(dividend, divisor, quotient, remainder);
    BigVec twice = remainder;
    shift_left_1_big(twice);
    if (cmp_big(twice, divisor) >= 0) add_small_big(quotient, 1);
    Fixed out;
    out.neg = neg && !big_is_zero(quotient);
    out.mag.fill(0);
    for (int i = 0; i < kLimbs && i < (int)quotient.size(); ++i) {
        out.mag[i] = quotient[i];
    }
    return out;
}

Fixed make_c(const DecimalVal& centre, int offset) {
    int e_common = std::max(centre.frac_digits, 52);
    BigVec centre_scaled = centre.mag;
    mul_pow10_big(centre_scaled, e_common - centre.frac_digits);
    BigVec offset_mag{static_cast<std::uint64_t>(std::abs(offset) * 3)};
    mul_pow10_big(offset_mag, e_common - 52);
    bool offset_neg = offset < 0;
    bool centre_zero = big_is_zero(centre_scaled);
    bool offset_zero = big_is_zero(offset_mag);
    if (offset_zero) {
        return convert_to_fixed(centre_scaled, centre.neg, e_common);
    }
    if (centre_zero) {
        return convert_to_fixed(offset_mag, offset_neg, e_common);
    }
    BigVec total_mag;
    bool total_neg = false;
    if (centre.neg == offset_neg) {
        add_big(centre_scaled, offset_mag, total_mag);
        total_neg = centre.neg;
    } else {
        int c = cmp_big(centre_scaled, offset_mag);
        if (c == 0) {
            return Fixed{};
        } else if (c > 0) {
            total_mag = centre_scaled;
            sub_big(total_mag, offset_mag);
            total_neg = centre.neg;
        } else {
            total_mag = offset_mag;
            sub_big(total_mag, centre_scaled);
            total_neg = offset_neg;
        }
    }
    return convert_to_fixed(total_mag, total_neg, e_common);
}

int escape_count(const Fixed& cx, const Fixed& cy) {
    // Thresholds.
    static const std::uint64_t two_mag[kLimbs] = {0, 0, 0, 0, 2};
    static const std::uint64_t sqrt2_mag[kLimbs] = {
        15721882728060629546ULL, 4242040607594729625ULL,
        12896923290648804670ULL, 7640891576956012808ULL, 1ULL};
    static const std::uint64_t four_thr[kProdLimbs] = {
        0, 0, 0, 0, 0, 0, 0, 0, 4, 0};

    Mag x{};
    Mag y{};
    bool x_neg = false;
    bool y_neg = false;

    for (int n = 1; n <= kMaxIter; ++n) {
        std::uint64_t sqx[kProdLimbs];
        std::uint64_t sqy[kProdLimbs];
        std::uint64_t prod[kProdLimbs];
        mul_mag(x, x, sqx);
        mul_mag(y, y, sqy);
        mul_mag(x, y, prod);

        // new_x = floor((x^2 - y^2) / 2^256) + cx, with floor for
        // negative difference.
        Mag diff_mag{};
        bool diff_neg = false;
        int c = cmp_mag_n(sqx, sqy, kProdLimbs);
        if (c == 0) {
            diff_mag.fill(0);
            diff_neg = false;
        } else if (c > 0) {
            std::uint64_t d[kProdLimbs];
            sub_mag_n(sqx, sqy, d, kProdLimbs);
            for (int i = 0; i < kLimbs; ++i) diff_mag[i] = d[i + 4];
            diff_neg = false;
        } else {
            std::uint64_t d[kProdLimbs];
            sub_mag_n(sqy, sqx, d, kProdLimbs);
            bool low_nonzero = false;
            for (int i = 0; i < 4; ++i) {
                if (d[i] != 0) {
                    low_nonzero = true;
                    break;
                }
            }
            for (int i = 0; i < kLimbs; ++i) diff_mag[i] = d[i + 4];
            if (low_nonzero) {
                std::uint64_t cr = 1;
                for (int i = 0; i < kLimbs && cr != 0; ++i) {
                    __uint128_t cur = (__uint128_t)diff_mag[i] + cr;
                    diff_mag[i] = (std::uint64_t)cur;
                    cr = (std::uint64_t)(cur >> 64);
                }
            }
            diff_neg = true;
        }
        Mag nx{};
        bool nx_neg = false;
        add_signed(diff_neg, diff_mag, cx.neg, cx.mag, nx_neg, nx);

        // new_y = floor(2*x*y / 2^256) + cy.
        Mag prod2{};
        bool prod_neg = false;
        bool prod_zero = true;
        for (std::uint64_t v : x) {
            if (v != 0) {
                prod_zero = false;
                break;
            }
        }
        if (prod_zero) {
            for (std::uint64_t v : y) {
                if (v != 0) {
                    prod_zero = false;
                    break;
                }
            }
        }
        if (prod_zero) {
            prod2.fill(0);
            prod_neg = false;
        } else {
            for (int i = 0; i < kLimbs; ++i) {
                prod2[i] = (prod[i + 3] >> 63) | (prod[i + 4] << 1);
            }
            prod_neg = (x_neg != y_neg);
        }
        Mag ny{};
        bool ny_neg = false;
        add_signed(prod_neg, prod2, cy.neg, cy.mag, ny_neg, ny);

        bool escaped = false;
        if (cmp_mag_n(nx.data(), two_mag, kLimbs) > 0 ||
            cmp_mag_n(ny.data(), two_mag, kLimbs) > 0) {
            escaped = true;
        } else if (cmp_mag_n(nx.data(), sqrt2_mag, kLimbs) <= 0 &&
                   cmp_mag_n(ny.data(), sqrt2_mag, kLimbs) <= 0) {
            escaped = false;
        } else {
            std::uint64_t snx[kProdLimbs];
            std::uint64_t sny[kProdLimbs];
            std::uint64_t sum[kProdLimbs];
            mul_mag(nx, nx, snx);
            mul_mag(ny, ny, sny);
            add_mag_n(snx, sny, sum, kProdLimbs);
            if (cmp_mag_n(sum, four_thr, kProdLimbs) > 0) escaped = true;
        }
        if (escaped) return n;
        x = nx;
        y = ny;
        x_neg = nx_neg;
        y_neg = ny_neg;
    }
    return 0;
}

} // namespace

int main() {
    std::ifstream in("centre.txt");
    if (!in) return 1;
    std::string key;
    std::string value;
    DecimalVal cx_dec;
    DecimalVal cy_dec;
    bool have_x = false;
    bool have_y = false;
    while (in >> key >> value) {
        if (key == "x") {
            cx_dec = parse_decimal(value);
            have_x = true;
        } else if (key == "y") {
            cy_dec = parse_decimal(value);
            have_y = true;
        }
    }
    if (!have_x || !have_y) return 1;

    std::vector<Fixed> cx_vals;
    std::vector<Fixed> cy_vals;
    cx_vals.reserve(241);
    cy_vals.reserve(161);
    for (int dx = -120; dx <= 120; ++dx) cx_vals.push_back(make_c(cx_dec, dx));
    for (int dy = -80; dy <= 80; ++dy) cy_vals.push_back(make_c(cy_dec, dy));

    std::vector<std::uint16_t> counts((std::size_t)kRows * kCols, 0);

#pragma omp parallel for schedule(static)
    for (int idx = 0; idx < kRows * kCols; ++idx) {
        int i = idx / kCols;
        int j = idx % kCols;
        int dx = j - 120;
        int dy = 80 - i;
        counts[idx] = static_cast<std::uint16_t>(
            escape_count(cx_vals[dx + 120], cy_vals[dy + 80]));
    }

    long long inside = 0;
    long long smallest = 0;
    long long total = 0;
    for (std::uint16_t v : counts) {
        total += v;
        if (v == 0) {
            ++inside;
        } else if (smallest == 0 || v < smallest) {
            smallest = v;
        }
    }

    std::ofstream bin("counts.bin", std::ios::binary);
    if (!bin) return 1;
    bin.write(reinterpret_cast<const char*>(counts.data()),
              (std::streamsize)counts.size() * sizeof(std::uint16_t));
    bin.close();

    std::ofstream json("results.json");
    if (!json) return 1;
    json << "{\"inside\": " << inside << ", \"smallest\": " << smallest
         << ", \"total\": " << total << "}\n";
    return 0;
}
