#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <cmath>

struct Fix {
    std::uint64_t w[9]; // 576 bits, two's complement, scale 2^512
};

static bool fix_is_negative(const Fix &a) {
    return (a.w[8] >> 63) != 0;
}

static Fix fix_negate(Fix a) {
    std::uint64_t carry = 1;
    for (int i = 0; i < 9; ++i) {
        std::uint64_t v = ~a.w[i] + carry;
        carry = (v < ~a.w[i]) ? 1 : 0;
        a.w[i] = v;
    }
    return a;
}

static Fix fix_add(const Fix &a, const Fix &b) {
    Fix r;
    unsigned __int128 carry = 0;
    for (int i = 0; i < 9; ++i) {
        unsigned __int128 s = (unsigned __int128)a.w[i] + b.w[i] + carry;
        r.w[i] = (std::uint64_t)s;
        carry = s >> 64;
    }
    return r;
}

static Fix fix_sub(const Fix &a, const Fix &b) {
    Fix nb = b;
    nb.w[0] = ~nb.w[0];
    // negate b
    std::uint64_t carry = 1;
    for (int i = 0; i < 9; ++i) {
        std::uint64_t v = ~b.w[i] + carry;
        carry = (v < ~b.w[i]) ? 1 : 0;
        nb.w[i] = v;
    }
    return fix_add(a, nb);
}

static Fix fix_mul_small(const Fix &a, int m) {
    if (m == 0) {
        Fix r{};
        return r;
    }
    bool neg = (m < 0) != fix_is_negative(a);
    Fix mag = fix_is_negative(a) ? fix_negate(a) : a;
    std::uint64_t um = (std::uint64_t)(m < 0 ? -m : m);
    Fix r{};
    unsigned __int128 carry = 0;
    for (int i = 0; i < 9; ++i) {
        unsigned __int128 s = (unsigned __int128)mag.w[i] * um + carry;
        r.w[i] = (std::uint64_t)s;
        carry = s >> 64;
    }
    return neg ? fix_negate(r) : r;
}

// Returns a*b >> 320 (scale 2^512), i.e. (a*b) as Fix.
static Fix fix_mul_shift(const Fix &a, const Fix &b) {
    bool neg = fix_is_negative(a) != fix_is_negative(b);
    std::uint64_t ma[9];
    std::uint64_t mb[9];
    Fix na = fix_is_negative(a) ? fix_negate(a) : a;
    Fix nb = fix_is_negative(b) ? fix_negate(b) : b;
    for (int i = 0; i < 9; ++i) {
        ma[i] = na.w[i];
        mb[i] = nb.w[i];
    }
    std::uint64_t res[18] = {};
    for (int i = 0; i < 9; ++i) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < 9; ++j) {
            unsigned __int128 s = (unsigned __int128)ma[i] * mb[j] + res[i + j] + carry;
            res[i + j] = (std::uint64_t)s;
            carry = s >> 64;
        }
        int k = i + 9;
        while (carry != 0 && k < 18) {
            unsigned __int128 s = (unsigned __int128)res[k] + carry;
            res[k] = (std::uint64_t)s;
            carry = s >> 64;
            ++k;
        }
    }
    Fix r;
    for (int i = 0; i < 9; ++i) r.w[i] = res[i + 8];
    return neg ? fix_negate(r) : r;
}

static double fix_to_double(const Fix &a) {
    Fix mag = fix_is_negative(a) ? fix_negate(a) : a;
    double v = (double)mag.w[8] + (double)mag.w[7] * 5.421010862427522e-20;
    return fix_is_negative(a) ? -v : v;
}

static bool fix_greater_than_2_pow_322(const Fix &a) {
    // a is assumed >= 0; check a > 2^514 (limb 8 == 4, rest 0)
    if (a.w[8] > 4) return true;
    if (a.w[8] < 4) return false;
    for (int i = 7; i >= 0; --i) {
        if (a.w[i] != 0) return true;
    }
    return false;
}

static bool escape_exact(const Fix &x, const Fix &y) {
    Fix xs = fix_mul_shift(x, x);
    Fix ys = fix_mul_shift(y, y);
    Fix s = fix_add(xs, ys);
    return fix_greater_than_2_pow_322(s);
}

static std::uint16_t count_for(const Fix &cx, const Fix &cy) {
    Fix x{};
    Fix y{};
    for (int n = 1; n <= 5000; ++n) {
        Fix x2 = fix_mul_shift(x, x);
        Fix y2 = fix_mul_shift(y, y);
        Fix xr = fix_sub(fix_sub(x2, y2), Fix{});
        xr = fix_add(xr, cx);
        Fix xy = fix_mul_shift(x, y);
        Fix yr = fix_add(fix_add(xy, xy), cy);
        double dx = fix_to_double(xr);
        double dy = fix_to_double(yr);
        double norm = dx * dx + dy * dy;
        bool esc;
        if (norm < 3.999999999) {
            esc = false;
        } else if (norm > 4.000000001) {
            esc = true;
        } else {
            esc = escape_exact(xr, yr);
        }
        if (esc) return (std::uint16_t)n;
        x = xr;
        y = yr;
    }
    return 0;
}

// Parse decimal string (e.g. "-0.101...") with 60 fractional digits,
// return value * 2^512 floored (magnitude), sign applied.
static Fix parse_decimal_scaled(const std::string &s) {
    bool neg = false;
    std::size_t pos = 0;
    if (!s.empty() && s[0] == '-') {
        neg = true;
        pos = 1;
    } else if (!s.empty() && s[0] == '+') {
        pos = 1;
    }
    std::vector<std::uint64_t> big(1, 0);
    int frac_digits = 0;
    bool in_frac = false;
    for (std::size_t i = pos; i < s.size(); ++i) {
        if (s[i] == '.') {
            in_frac = true;
            continue;
        }
        if (s[i] < '0' || s[i] > '9') continue;
        if (in_frac) ++frac_digits;
        unsigned __int128 carry = (unsigned __int128)(s[i] - '0');
        for (std::size_t k = 0; k < big.size(); ++k) {
            unsigned __int128 v = (unsigned __int128)big[k] * 10 + carry;
            big[k] = (std::uint64_t)v;
            carry = v >> 64;
        }
        while (carry != 0) {
            big.push_back((std::uint64_t)carry);
            carry >>= 64;
        }
    }
    // shift left by 512 bits (8 limbs)
    for (int i = 0; i < 8; ++i) big.insert(big.begin(), 0);
    // divide by 10^frac_digits: divide by 10^6 repeatedly, then remainder
    int remaining = frac_digits;
    auto divide_small = [&](std::uint64_t d) {
        unsigned __int128 rem = 0;
        for (std::size_t k = big.size(); k-- > 0;) {
            unsigned __int128 v = (rem << 64) | big[k];
            big[k] = (std::uint64_t)(v / d);
            rem = v % d;
        }
        while (big.size() > 1 && big.back() == 0) big.pop_back();
    };
    while (remaining >= 6) {
        divide_small(1000000ULL);
        remaining -= 6;
    }
    if (remaining > 0) {
        std::uint64_t d = 1;
        for (int i = 0; i < remaining; ++i) d *= 10ULL;
        divide_small(d);
    }
    Fix r{};
    for (int i = 0; i < 9 && i < (int)big.size(); ++i) r.w[i] = big[i];
    return neg ? fix_negate(r) : r;
}

static Fix parse_offset_scaled() {
    // 3e-52
    std::vector<std::uint64_t> big(1, 3);
    for (int i = 0; i < 8; ++i) big.insert(big.begin(), 0);
    auto divide_small = [&](std::uint64_t d) {
        unsigned __int128 rem = 0;
        for (std::size_t k = big.size(); k-- > 0;) {
            unsigned __int128 v = (rem << 64) | big[k];
            big[k] = (std::uint64_t)(v / d);
            rem = v % d;
        }
        while (big.size() > 1 && big.back() == 0) big.pop_back();
    };
    int remaining = 52;
    while (remaining >= 6) {
        divide_small(1000000ULL);
        remaining -= 6;
    }
    if (remaining > 0) {
        std::uint64_t d = 1;
        for (int i = 0; i < remaining; ++i) d *= 10ULL;
        divide_small(d);
    }
    Fix r{};
    for (int i = 0; i < 9 && i < (int)big.size(); ++i) r.w[i] = big[i];
    return r;
}

int main() {
    std::ifstream in("centre.txt");
    if (!in) {
        std::cerr << "cannot open centre.txt\n";
        return 1;
    }
    std::string line1, line2;
    if (!std::getline(in, line1) || !std::getline(in, line2)) {
        std::cerr << "bad centre.txt\n";
        return 1;
    }
    auto extract = [](const std::string &line) {
        std::size_t p = line.find(' ');
        if (p == std::string::npos) return std::string();
        std::string v = line.substr(p + 1);
        while (!v.empty() && (v.back() == ' ' || v.back() == '\r' || v.back() == '\t')) v.pop_back();
        return v;
    };
    Fix cx0 = parse_decimal_scaled(extract(line1));
    Fix cy0 = parse_decimal_scaled(extract(line2));
    Fix step = parse_offset_scaled();

    const int rows = 160;
    const int cols = 240;
    std::vector<std::uint16_t> counts((std::size_t)rows * cols, 0);

#pragma omp parallel for schedule(static)
    for (int idx = 0; idx < rows * cols; ++idx) {
        int i = idx / cols;
        int j = idx % cols;
        Fix cx = fix_add(cx0, fix_mul_small(step, j - 120));
        Fix cy = fix_add(cy0, fix_mul_small(step, 80 - i));
        counts[(std::size_t)idx] = count_for(cx, cy);
    }

    std::ofstream out("counts.bin", std::ios::binary);
    if (!out) {
        std::cerr << "cannot write counts.bin\n";
        return 1;
    }
    for (std::size_t k = 0; k < counts.size(); ++k) {
        std::uint16_t v = counts[k];
        out.put((char)(v & 0xFF));
        out.put((char)((v >> 8) & 0xFF));
    }
    out.close();

    long long inside = 0;
    long long smallest = -1;
    long long total = 0;
    for (std::uint16_t v : counts) {
        total += v;
        if (v == 0) ++inside;
        else if (smallest < 0 || (long long)v < smallest) smallest = (long long)v;
    }
    if (smallest < 0) smallest = 0;
    std::ofstream js("results.json");
    if (!js) {
        std::cerr << "cannot write results.json\n";
        return 1;
    }
    js << "{\"inside\": " << inside << ", \"smallest\": " << smallest << ", \"total\": " << total << "}\n";
    return 0;
}
