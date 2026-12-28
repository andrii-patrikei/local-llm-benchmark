#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

// Fixed-point arithmetic with 256-bit signed integers, scaled by 2^P.
// P = 252 gives about 76 decimal digits of precision, far above the
// roughly 53 digits needed to resolve the 3e-52 grid spacing after the
// amplification over one 199-step cycle.

constexpr int P = 252;
constexpr int ROWS = 160;
constexpr int COLS = 240;
constexpr int MAX_STEPS = 5000;

struct FP {
    std::uint64_t w[4]; // little endian, two's complement
};

FP fp_zero() {
    FP a{};
    a.w[0] = 0;
    a.w[1] = 0;
    a.w[2] = 0;
    a.w[3] = 0;
    return a;
}

bool fp_negative(const FP& a) {
    return (a.w[3] >> 63) != 0;
}

FP fp_negate(const FP& a) {
    FP r{};
    std::uint64_t carry = 1;
    for (int i = 0; i < 4; ++i) {
        std::uint64_t inv = ~a.w[i];
        unsigned __int128 cur = (unsigned __int128)inv + carry;
        r.w[i] = static_cast<std::uint64_t>(cur);
        carry = static_cast<std::uint64_t>(cur >> 64);
    }
    return r;
}

FP fp_abs(const FP& a) {
    if (fp_negative(a)) {
        return fp_negate(a);
    }
    return a;
}

FP fp_add(const FP& a, const FP& b) {
    FP r{};
    unsigned __int128 carry = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 cur = (unsigned __int128)a.w[i] + b.w[i] + carry;
        r.w[i] = static_cast<std::uint64_t>(cur);
        carry = cur >> 64;
    }
    return r;
}

FP fp_sub(const FP& a, const FP& b) {
    return fp_add(a, fp_negate(b));
}

// Product of two unsigned 256-bit numbers, returned as 512 bits.
void mul512(const FP& a, const FP& b, std::uint64_t out[8]) {
    for (int i = 0; i < 8; ++i) {
        out[i] = 0;
    }
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < 4; ++j) {
            unsigned __int128 cur =
                (unsigned __int128)a.w[i] * b.w[j] + out[i + j] + carry;
            out[i + j] = static_cast<std::uint64_t>(cur);
            carry = cur >> 64;
        }
        int k = i + 4;
        while (carry != 0 && k < 8) {
            unsigned __int128 cur = (unsigned __int128)out[k] + carry;
            out[k] = static_cast<std::uint64_t>(cur);
            carry = cur >> 64;
            ++k;
        }
    }
}

// Shift a 512-bit unsigned integer right by shift bits, keeping the
// low 256 bits. The caller guarantees the result fits in 256 bits.
FP shift_right512(const std::uint64_t in[8], int shift) {
    int word_shift = shift / 64;
    int bit_shift = shift % 64;
    FP r{};
    for (int i = 0; i < 4; ++i) {
        std::uint64_t low = in[i + word_shift] >> bit_shift;
        std::uint64_t high = 0;
        if (bit_shift != 0 && i + word_shift + 1 < 8) {
            high = in[i + word_shift + 1] << (64 - bit_shift);
        }
        r.w[i] = low | high;
    }
    return r;
}

struct SquareResult {
    FP shifted;             // (a^2 >> P), non-negative
    std::uint64_t prod[8]; // a^2, 512 bits
};

SquareResult square_fp(const FP& a) {
    FP a_abs = fp_abs(a);
    SquareResult res{};
    mul512(a_abs, a_abs, res.prod);
    res.shifted = shift_right512(res.prod, P);
    return res;
}

bool is_escaped(const SquareResult& sx, const SquareResult& sy) {
    // Check x^2 + y^2 > 4 * 2^(2P) = 2^(2P+2) = 2^506.
    std::uint64_t sum[8];
    unsigned __int128 carry = 0;
    for (int i = 0; i < 8; ++i) {
        unsigned __int128 cur = (unsigned __int128)sx.prod[i] + sy.prod[i] + carry;
        sum[i] = static_cast<std::uint64_t>(cur);
        carry = cur >> 64;
    }
    // Threshold: 2^(2P+2) has a single bit set.
    int threshold_word = (2 * P + 2) / 64;
    int threshold_bit = (2 * P + 2) % 64;
    for (int i = 7; i >= 0; --i) {
        std::uint64_t threshold =
            (i == threshold_word) ? (std::uint64_t(1) << threshold_bit) : 0;
        if (sum[i] > threshold) {
            return true;
        }
        if (sum[i] < threshold) {
            return false;
        }
    }
    return false; // exactly 4 is not > 2
}

std::uint16_t escape_count(const FP& cx, const FP& cy) {
    FP zx = fp_zero();
    FP zy = fp_zero();
    FP sqx_shifted = fp_zero();
    FP sqy_shifted = fp_zero();
    for (int step = 1; step <= MAX_STEPS; ++step) {
        FP nx = fp_add(fp_sub(sqx_shifted, sqy_shifted), cx);
        // ny = 2*zx*zy + cy, computed as signed (product >> (P-1)).
        FP zy_abs = fp_abs(zy);
        FP zx_abs = fp_abs(zx);
        std::uint64_t prod[8];
        mul512(zx_abs, zy_abs, prod);
        FP prod_shifted = shift_right512(prod, P - 1);
        if (fp_negative(zx) != fp_negative(zy)) {
            prod_shifted = fp_negate(prod_shifted);
        }
        FP ny = fp_add(prod_shifted, cy);
        SquareResult sx = square_fp(nx);
        SquareResult sy = square_fp(ny);
        if (is_escaped(sx, sy)) {
            return static_cast<std::uint16_t>(step);
        }
        zx = nx;
        zy = ny;
        sqx_shifted = sx.shifted;
        sqy_shifted = sy.shifted;
    }
    return 0;
}

// Big unsigned integers, 8 limbs (512 bits), for parsing decimal centres.

using Big = std::uint64_t[8];

void big_zero(Big b) {
    for (int i = 0; i < 8; ++i) {
        b[i] = 0;
    }
}

void big_mul_small_add(Big b, std::uint64_t m, std::uint64_t add) {
    unsigned __int128 carry = add;
    for (int i = 0; i < 8; ++i) {
        unsigned __int128 cur = (unsigned __int128)b[i] * m + carry;
        b[i] = static_cast<std::uint64_t>(cur);
        carry = cur >> 64;
    }
}

void big_add_small(Big b, std::uint64_t v) {
    unsigned __int128 carry = v;
    for (int i = 0; i < 8; ++i) {
        unsigned __int128 cur = (unsigned __int128)b[i] + carry;
        b[i] = static_cast<std::uint64_t>(cur);
        carry = cur >> 64;
        if (carry == 0) {
            break;
        }
    }
}

void big_sub_small(Big b, std::uint64_t v) {
    std::uint64_t borrow = v;
    for (int i = 0; i < 8; ++i) {
        std::uint64_t old = b[i];
        std::uint64_t sub = borrow;
        b[i] = old - sub;
        borrow = (old < sub) ? 1 : 0;
        if (borrow == 0) {
            break;
        }
    }
}

int big_compare(const Big& a, const Big& b) {
    for (int i = 7; i >= 0; --i) {
        if (a[i] > b[i]) {
            return 1;
        }
        if (a[i] < b[i]) {
            return -1;
        }
    }
    return 0;
}

void big_sub(const Big& a, const Big& b, Big out) {
    std::uint64_t borrow = 0;
    for (int i = 0; i < 8; ++i) {
        std::uint64_t sub = b[i] + borrow;
        std::uint64_t old = a[i];
        out[i] = old - sub;
        borrow = (old < sub) ? 1 : 0;
    }
}

void big_shift_left_one(Big b) {
    std::uint64_t carry = 0;
    for (int i = 0; i < 8; ++i) {
        std::uint64_t new_carry = b[i] >> 63;
        b[i] = (b[i] << 1) | carry;
        carry = new_carry;
    }
}

std::uint64_t big_get_bit(const Big& b, int bit) {
    return (b[bit / 64] >> (bit % 64)) & 1ULL;
}

void big_divide(const Big& num, const Big& den, Big out) {
    big_zero(out);
    Big rem{};
    big_zero(rem);
    for (int bit = 511; bit >= 0; --bit) {
        big_shift_left_one(rem);
        rem[0] |= big_get_bit(num, bit);
        if (big_compare(rem, den) >= 0) {
            Big diff{};
            big_sub(rem, den, diff);
            for (int i = 0; i < 8; ++i) {
                rem[i] = diff[i];
            }
            out[bit / 64] |= (std::uint64_t(1) << (bit % 64));
        }
    }
}

FP fp_from_decimal_magnitude(const Big& magnitude, int frac_digits,
                             bool negative) {
    Big den{};
    big_zero(den);
    den[0] = 1;
    for (int i = 0; i < frac_digits; ++i) {
        big_mul_small_add(den, 10, 0);
    }
    Big num{};
    big_zero(num);
    int word_shift = P / 64;
    int bit_shift = P % 64;
    for (int s = 0; s < 8; ++s) {
        if (magnitude[s] == 0) {
            continue;
        }
        int d = s + word_shift;
        if (d < 8) {
            num[d] |= magnitude[s] << bit_shift;
        }
        if (bit_shift != 0 && d + 1 < 8) {
            num[d + 1] |= magnitude[s] >> (64 - bit_shift);
        }
    }
    Big quotient{};
    big_divide(num, den, quotient);
    FP r{};
    for (int i = 0; i < 4; ++i) {
        r.w[i] = quotient[i];
    }
    if (negative) {
        r = fp_negate(r);
    }
    return r;
}

struct DecimalValue {
    bool negative = false;
    Big magnitude{};
    int frac_digits = 0;
};

DecimalValue parse_decimal(const std::string& text) {
    DecimalValue v{};
    big_zero(v.magnitude);
    std::size_t pos = 0;
    if (pos < text.size() && text[pos] == '-') {
        v.negative = true;
        ++pos;
    } else if (pos < text.size() && text[pos] == '+') {
        ++pos;
    }
    bool in_frac = false;
    for (; pos < text.size(); ++pos) {
        char c = text[pos];
        if (c == '.') {
            in_frac = true;
        } else if (c >= '0' && c <= '9') {
            big_mul_small_add(v.magnitude, 10,
                              static_cast<std::uint64_t>(c - '0'));
            if (in_frac) {
                ++v.frac_digits;
            }
        }
    }
    return v;
}

FP grid_fp(const DecimalValue& centre, long long offset_steps) {
    // s = 3e-52. In units of 10^(-frac_digits), one step is
    // 3 * 10^(frac_digits - 52). This is an integer for the given
    // input (frac_digits = 60). The magnitude of the centre is far
    // larger than 120 steps, so the sign never changes.
    long long power = 1;
    int exponent = centre.frac_digits - 52;
    for (int i = 0; i < exponent; ++i) {
        power *= 10;
    }
    long long step_unit = 3 * power;
    long long effective_delta = (centre.negative ? -1 : 1) *
                               offset_steps * step_unit;
    Big mag{};
    for (int i = 0; i < 8; ++i) {
        mag[i] = centre.magnitude[i];
    }
    if (effective_delta >= 0) {
        big_add_small(mag, static_cast<std::uint64_t>(effective_delta));
    } else {
        big_sub_small(mag, static_cast<std::uint64_t>(-effective_delta));
    }
    return fp_from_decimal_magnitude(mag, centre.frac_digits, centre.negative);
}

} // namespace

int main() {
    std::ifstream in("centre.txt");
    if (!in) {
        return 1;
    }
    std::string key1, value1, key2, value2;
    if (!(in >> key1 >> value1 >> key2 >> value2)) {
        return 1;
    }
    DecimalValue centre_x = parse_decimal(value1);
    DecimalValue centre_y = parse_decimal(value2);

    std::vector<FP> cx(COLS);
    std::vector<FP> cy(ROWS);
    for (int j = 0; j < COLS; ++j) {
        cx[static_cast<std::size_t>(j)] =
            grid_fp(centre_x, static_cast<long long>(j - 120));
    }
    for (int i = 0; i < ROWS; ++i) {
        cy[static_cast<std::size_t>(i)] =
            grid_fp(centre_y, static_cast<long long>(80 - i));
    }

    std::vector<std::uint16_t> counts(static_cast<std::size_t>(ROWS * COLS));
#pragma omp parallel for schedule(static)
    for (int i = 0; i < ROWS; ++i) {
        for (int j = 0; j < COLS; ++j) {
            counts[static_cast<std::size_t>(i * COLS + j)] =
                escape_count(cx[static_cast<std::size_t>(j)],
                             cy[static_cast<std::size_t>(i)]);
        }
    }

    long long inside = 0;
    long long smallest = 0;
    long long total = 0;
    bool have_nonzero = false;
    for (std::uint16_t c : counts) {
        total += c;
        if (c == 0) {
            ++inside;
        } else {
            if (!have_nonzero || c < smallest) {
                smallest = c;
            }
            have_nonzero = true;
        }
    }

    {
        std::ofstream out("counts.bin", std::ios::binary);
        if (!out) {
            return 1;
        }
        for (std::uint16_t c : counts) {
            char low = static_cast<char>(c & 0xFF);
            char high = static_cast<char>((c >> 8) & 0xFF);
            out.write(&low, 1);
            out.write(&high, 1);
        }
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
