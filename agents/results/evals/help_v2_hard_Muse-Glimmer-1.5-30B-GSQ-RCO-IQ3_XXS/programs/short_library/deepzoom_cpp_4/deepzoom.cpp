#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct Fixed {
    std::array<std::uint32_t, 8> w{};
};

static bool isNegative(const Fixed& a) {
    return (a.w[7] >> 31) != 0;
}

static Fixed negFixed(const Fixed& a) {
    Fixed r{};
    std::uint64_t carry = 1;
    for (int i = 0; i < 8; ++i) {
        std::uint64_t v = (~static_cast<std::uint64_t>(a.w[i]) + carry) & 0xffffffffULL;
        carry = (static_cast<std::uint64_t>(~a.w[i]) + carry) >> 32;
        r.w[i] = static_cast<std::uint32_t>(v);
    }
    return r;
}

static Fixed addFixed(const Fixed& a, const Fixed& b) {
    Fixed r{};
    std::uint64_t carry = 0;
    for (int i = 0; i < 8; ++i) {
        std::uint64_t v = static_cast<std::uint64_t>(a.w[i]) + b.w[i] + carry;
        r.w[i] = static_cast<std::uint32_t>(v & 0xffffffffULL);
        carry = v >> 32;
    }
    return r;
}

static Fixed subFixed(const Fixed& a, const Fixed& b) {
    return addFixed(a, negFixed(b));
}

static Fixed doubleFixed(const Fixed& a) {
    Fixed r{};
    std::uint32_t carry = 0;
    for (int i = 0; i < 8; ++i) {
        std::uint64_t v = static_cast<std::uint64_t>(a.w[i]) << 1;
        r.w[i] = static_cast<std::uint32_t>((v & 0xffffffffULL) | carry);
        carry = static_cast<std::uint32_t>(v >> 32);
    }
    return r;
}

// Returns a*b / 2^252, truncated toward zero.
static Fixed mulShift(const Fixed& a, const Fixed& b) {
    bool neg = isNegative(a) != isNegative(b);
    Fixed am = isNegative(a) ? negFixed(a) : a;
    Fixed bm = isNegative(b) ? negFixed(b) : b;
    std::array<std::uint32_t, 16> p{};
    for (int i = 0; i < 8; ++i) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < 8; ++j) {
            unsigned __int128 t = static_cast<unsigned __int128>(am.w[i]) * bm.w[j] + p[i + j] + carry;
            p[i + j] = static_cast<std::uint32_t>(t & 0xffffffffULL);
            carry = t >> 32;
        }
        // carry is < 2^32 here.
        p[i + 8] += static_cast<std::uint32_t>(carry);
    }
    Fixed r{};
    for (int i = 0; i < 8; ++i) {
        r.w[i] = static_cast<std::uint32_t>((p[i + 7] >> 28) | (static_cast<std::uint64_t>(p[i + 8]) << 4));
    }
    if (neg) r = negFixed(r);
    return r;
}

static long double fixedToLongDouble(const Fixed& a) {
    bool neg = isNegative(a);
    Fixed m = neg ? negFixed(a) : a;
    long double v = 0.0L;
    long double pow32 = 1.0L;
    for (int i = 0; i < 8; ++i) {
        v += pow32 * static_cast<long double>(m.w[i]);
        pow32 *= 4294967296.0L; // 2^32
    }
    v /= (pow32 / 16.0L); // divide by 2^252
    return neg ? -v : v;
}

// Convert a decimal string (sign included) to Fixed scaled by 2^252,
// i.e. floor(|value| * 2^252) with the sign applied.
static Fixed decimalToFixed(const std::string& s) {
    bool neg = false;
    std::size_t pos = 0;
    if (!s.empty() && s[0] == '-') {
        neg = true;
        pos = 1;
    } else if (!s.empty() && s[0] == '+') {
        pos = 1;
    }
    // Magnitude as little-endian base-2^32 integer.
    std::vector<std::uint32_t> mag{0};
    for (; pos < s.size(); ++pos) {
        if (s[pos] == '.') continue;
        if (s[pos] < '0' || s[pos] > '9') continue;
        std::uint32_t digit = static_cast<std::uint32_t>(s[pos] - '0');
        std::uint64_t carry = digit;
        for (std::size_t i = 0; i < mag.size(); ++i) {
            std::uint64_t v = static_cast<std::uint64_t>(mag[i]) * 10ULL + carry;
            mag[i] = static_cast<std::uint32_t>(v & 0xffffffffULL);
            carry = v >> 32;
        }
        if (carry != 0) mag.push_back(static_cast<std::uint32_t>(carry));
    }
    std::size_t fracDigits = 0;
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '.') {
            for (std::size_t k = i + 1; k < s.size(); ++k) {
                if (s[k] >= '0' && s[k] <= '9') ++fracDigits;
            }
            break;
        }
    }
    // Shift left by 252 bits: 7 base-2^32 limbs plus 28 bits.
    mag.insert(mag.begin(), 7, 0);
    {
        std::uint64_t carry = 0;
        for (std::size_t i = 0; i < mag.size(); ++i) {
            std::uint64_t v = (static_cast<std::uint64_t>(mag[i]) << 28) | carry;
            mag[i] = static_cast<std::uint32_t>(v & 0xffffffffULL);
            carry = v >> 32;
        }
        if (carry != 0) mag.push_back(static_cast<std::uint32_t>(carry));
    }
    // Divide by 10^fracDigits by repeated division by 10.
    for (std::size_t d = 0; d < fracDigits; ++d) {
        std::uint64_t carry = 0;
        for (std::size_t i = mag.size(); i-- > 0;) {
            std::uint64_t cur = carry * 4294967296ULL + mag[i];
            mag[i] = static_cast<std::uint32_t>(cur / 10ULL);
            carry = cur % 10ULL;
        }
        while (mag.size() > 1 && mag.back() == 0) mag.pop_back();
    }
    Fixed r{};
    for (int i = 0; i < 8 && i < static_cast<int>(mag.size()); ++i) r.w[i] = mag[i];
    if (neg) r = negFixed(r);
    return r;
}

int main() {
    std::ifstream in("centre.txt");
    if (!in) return 1;
    std::string line;
    std::string xs, ys;
    while (std::getline(in, line)) {
        std::size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string key = line.substr(0, sp);
        std::string val = line.substr(sp + 1);
        // Trim leading spaces in value.
        while (!val.empty() && val[0] == ' ') val.erase(val.begin());
        if (key == "x") xs = val;
        else if (key == "y") ys = val;
    }
    if (xs.empty() || ys.empty()) return 1;

    Fixed cx = decimalToFixed(xs);
    Fixed cy = decimalToFixed(ys);

    const int MAXN = 5000;
    std::vector<std::array<long double, 2>> ref;
    ref.reserve(MAXN);
    Fixed zx{}, zy{};
    for (int n = 0; n < MAXN; ++n) {
        Fixed nx = subFixed(mulShift(zx, zx), mulShift(zy, zy));
        nx = addFixed(nx, cx);
        Fixed ny = doubleFixed(mulShift(zx, zy));
        ny = addFixed(ny, cy);
        zx = nx;
        zy = ny;
        ref.push_back({fixedToLongDouble(zx), fixedToLongDouble(zy)});
    }

    const int COLS = 240;
    const int ROWS = 160;
    std::vector<std::uint16_t> counts(static_cast<std::size_t>(ROWS) * COLS, 0);

    const long double stepScale = 3.0L * 1e-52L;

#pragma omp parallel for schedule(static)
    for (int i = 0; i < ROWS; ++i) {
        for (int j = 0; j < COLS; ++j) {
            long double dcx = static_cast<long double>(j - 120) * stepScale;
            long double dcy = static_cast<long double>(80 - i) * stepScale;
            long double dx = 0.0L;
            long double dy = 0.0L;
            std::uint16_t cnt = 0;
            for (int n = 0; n < MAXN; ++n) {
                long double px = (n == 0) ? 0.0L : ref[n - 1][0];
                long double py = (n == 0) ? 0.0L : ref[n - 1][1];
                long double ndx = 2.0L * (px * dx - py * dy) + (dx * dx - dy * dy) + dcx;
                long double ndy = 2.0L * (px * dy + py * dx) + 2.0L * dx * dy + dcy;
                dx = ndx;
                dy = ndy;
                long double x = ref[n][0] + dx;
                long double y = ref[n][1] + dy;
                if (x * x + y * y > 4.0L) {
                    cnt = static_cast<std::uint16_t>(n + 1);
                    break;
                }
            }
            counts[static_cast<std::size_t>(i) * COLS + j] = cnt;
        }
    }

    std::ofstream out("counts.bin", std::ios::binary);
    if (!out) return 1;
    for (std::uint16_t v : counts) {
        std::uint8_t lo = static_cast<std::uint8_t>(v & 0xff);
        std::uint8_t hi = static_cast<std::uint8_t>((v >> 8) & 0xff);
        out.put(static_cast<char>(lo));
        out.put(static_cast<char>(hi));
    }
    out.close();

    long long inside = 0;
    long long smallest = -1;
    long long total = 0;
    for (std::uint16_t v : counts) {
        total += v;
        if (v == 0) ++inside;
        else if (smallest < 0 || v < smallest) smallest = v;
    }
    std::ofstream json("results.json");
    if (!json) return 1;
    json << "{\"inside\": " << inside << ", \"smallest\": " << smallest << ", \"total\": " << total << "}\n";
    return 0;
}
