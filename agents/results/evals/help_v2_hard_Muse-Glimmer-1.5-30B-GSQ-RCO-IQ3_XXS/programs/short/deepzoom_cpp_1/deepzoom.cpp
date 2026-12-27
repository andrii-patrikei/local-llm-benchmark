#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <omp.h>

namespace {

// Fixed-point values scaled by 2^320, stored in 6 little-endian
// uint64 limbs as two's-complement signed integers.
constexpr int kLimbs = 6;
constexpr int kFracBits = 320; // 5 limbs exactly
constexpr int kRows = 160;
constexpr int kCols = 240;
constexpr int kMaxIter = 5000;

struct Big {
    std::array<std::uint64_t, kLimbs> a{};
};

bool isNegative(const Big& v) {
    return (v.a[kLimbs - 1] >> 63) != 0;
}

void negateInPlace(Big& v) {
    std::uint64_t carry = 1;
    for (int i = 0; i < kLimbs; ++i) {
        std::uint64_t x = ~v.a[i];
        std::uint64_t sum = x + carry;
        carry = (sum < x) ? 1 : 0;
        v.a[i] = sum;
    }
}

Big addBig(const Big& x, const Big& y) {
    Big r;
    std::uint64_t carry = 0;
    for (int i = 0; i < kLimbs; ++i) {
        __int128 sum = (__int128)x.a[i] + y.a[i] + carry;
        r.a[i] = static_cast<std::uint64_t>(sum);
        carry = (sum >> 64) != 0 ? 1 : 0;
    }
    return r;
}

Big subBig(const Big& x, const Big& y) {
    Big r;
    std::uint64_t borrow = 0;
    for (int i = 0; i < kLimbs; ++i) {
        __int128 diff = (__int128)x.a[i] - y.a[i] - borrow;
        r.a[i] = static_cast<std::uint64_t>(diff);
        borrow = (diff < 0) ? 1 : 0;
    }
    return r;
}

Big doubleBig(const Big& x) {
    Big r;
    std::uint64_t carry = 0;
    for (int i = 0; i < kLimbs; ++i) {
        r.a[i] = (x.a[i] << 1) | carry;
        carry = x.a[i] >> 63;
    }
    return r;
}

// Truncated product: (x * y) / 2^320, rounding toward zero.
Big mulBig(const Big& x, const Big& y) {
    std::array<std::uint64_t, kLimbs> magX = x.a;
    std::array<std::uint64_t, kLimbs> magY = y.a;
    bool neg = isNegative(x) != isNegative(y);
    if (isNegative(x)) {
        Big tmp;
        tmp.a = magX;
        negateInPlace(tmp);
        magX = tmp.a;
    }
    if (isNegative(y)) {
        Big tmp;
        tmp.a = magY;
        negateInPlace(tmp);
        magY = tmp.a;
    }
    std::array<std::uint64_t, 12> prod{};
    for (int i = 0; i < kLimbs; ++i) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < kLimbs; ++j) {
            unsigned __int128 t =
                (unsigned __int128)magX[i] * magY[j] + prod[i + j] + carry;
            prod[i + j] = static_cast<std::uint64_t>(t);
            carry = t >> 64;
        }
        int k = i + kLimbs;
        while (carry != 0 && k < 12) {
            unsigned __int128 t = (unsigned __int128)prod[k] + carry;
            prod[k] = static_cast<std::uint64_t>(t);
            carry = t >> 64;
            ++k;
        }
    }
    Big r;
    for (int i = 0; i < kLimbs; ++i) {
        r.a[i] = prod[i + kFracBits / 64];
    }
    if (neg) negateInPlace(r);
    return r;
}

bool greaterThanFour(const Big& v) {
    // Threshold 4 << 320: only limb 5 equals 4. v is a sum of squares,
    // hence non-negative, so an unsigned lexicographic comparison works.
    for (int i = kLimbs - 1; i >= 0; --i) {
        std::uint64_t threshold = (i == kLimbs - 1) ? 4ULL : 0ULL;
        if (v.a[i] > threshold) return true;
        if (v.a[i] < threshold) return false;
    }
    return false;
}

// Convert an unsigned big integer (little-endian limbs) divided by
// 10^power, after a left shift of 320 bits. Returns the low 6 limbs,
// negated if negative.
Big fromBigIntegerShiftedDiv10(const std::array<std::uint64_t, 24>& src,
                               int power, bool negative) {
    std::array<std::uint64_t, 24> n{};
    for (int i = 0; i + 5 < 24; ++i) {
        n[i + 5] = src[i];
    }
    for (int iter = 0; iter < power; ++iter) {
        std::uint64_t rem = 0;
        for (int i = 23; i >= 0; --i) {
            __int128 cur = (__int128)rem << 64 | n[i];
            n[i] = static_cast<std::uint64_t>(cur / 10);
            rem = static_cast<std::uint64_t>(cur % 10);
        }
    }
    Big r;
    for (int i = 0; i < kLimbs; ++i) r.a[i] = n[i];
    if (negative) negateInPlace(r);
    return r;
}

Big parseDecimal(const std::string& s) {
    bool negative = false;
    std::size_t pos = 0;
    if (pos < s.size() && (s[pos] == '-' || s[pos] == '+')) {
        negative = (s[pos] == '-');
        ++pos;
    }
    std::array<std::uint64_t, 24> mag{};
    int fracDigits = 0;
    bool inFrac = false;
    for (; pos < s.size(); ++pos) {
        if (s[pos] == '.') {
            inFrac = true;
            continue;
        }
        if (s[pos] < '0' || s[pos] > '9') continue;
        if (inFrac) ++fracDigits;
        std::uint64_t digit = static_cast<std::uint64_t>(s[pos] - '0');
        std::uint64_t carry = digit;
        for (int i = 0; i < 24; ++i) {
            __int128 t = (__int128)mag[i] * 10 + carry;
            mag[i] = static_cast<std::uint64_t>(t);
            carry = static_cast<std::uint64_t>(t >> 64);
        }
    }
    return fromBigIntegerShiftedDiv10(mag, fracDigits, negative);
}

Big offsetScaled(std::int64_t coefficient) {
    // coefficient * 3e-52, as a fixed-point value.
    bool negative = coefficient < 0;
    std::uint64_t magVal =
        negative ? static_cast<std::uint64_t>(-coefficient)
                 : static_cast<std::uint64_t>(coefficient);
    magVal *= 3ULL;
    std::array<std::uint64_t, 24> mag{};
    mag[0] = magVal;
    return fromBigIntegerShiftedDiv10(mag, 52, negative);
}

std::uint16_t countFor(const Big& cx, const Big& cy) {
    Big x{};
    Big y{};
    // Products of the current z, carried over from the previous step.
    Big px{};
    Big py{};
    Big pxy{};
    for (int n = 1; n <= kMaxIter; ++n) {
        Big nx = subBig(addBig(px, cx), py);
        Big ny = addBig(doubleBig(pxy), cy);
        Big nsx = mulBig(nx, nx);
        Big nsy = mulBig(ny, ny);
        if (greaterThanFour(addBig(nsx, nsy))) {
            return static_cast<std::uint16_t>(n);
        }
        x = nx;
        y = ny;
        px = nsx;
        py = nsy;
        pxy = mulBig(x, y);
    }
    return 0;
}

} // namespace

int main() {
    std::ifstream in("centre.txt");
    if (!in) return 1;
    std::string line;
    std::string xs;
    std::string ys;
    while (std::getline(in, line)) {
        if (line.size() >= 2 && line[0] == 'x' && line[1] == ' ') {
            xs = line.substr(2);
        } else if (line.size() >= 2 && line[0] == 'y' && line[1] == ' ') {
            ys = line.substr(2);
        }
    }
    Big cx0 = parseDecimal(xs);
    Big cy0 = parseDecimal(ys);

    std::vector<Big> cxs(kCols);
    std::vector<Big> cys(kRows);
    for (int j = 0; j < kCols; ++j) {
        cxs[j] = addBig(cx0, offsetScaled(j - 120));
    }
    for (int i = 0; i < kRows; ++i) {
        cys[i] = addBig(cy0, offsetScaled(80 - i));
    }

    std::vector<std::uint16_t> counts(kRows * kCols);
    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < kRows * kCols; ++idx) {
        int i = idx / kCols;
        int j = idx % kCols;
        counts[idx] = countFor(cxs[j], cys[i]);
    }

    std::ofstream out("counts.bin", std::ios::binary);
    if (!out) return 1;
    out.write(reinterpret_cast<const char*>(counts.data()),
              static_cast<std::streamsize>(counts.size() * sizeof(std::uint16_t)));
    out.close();

    long long inside = 0;
    long long smallest = 0;
    long long total = 0;
    bool seen = false;
    for (std::uint16_t c : counts) {
        total += c;
        if (c == 0) {
            ++inside;
        } else if (!seen || c < smallest) {
            smallest = c;
            seen = true;
        }
    }
    std::ofstream json("results.json");
    if (!json) return 1;
    json << "{\"inside\": " << inside << ", \"smallest\": " << smallest
         << ", \"total\": " << total << "}\n";
    return 0;
}
