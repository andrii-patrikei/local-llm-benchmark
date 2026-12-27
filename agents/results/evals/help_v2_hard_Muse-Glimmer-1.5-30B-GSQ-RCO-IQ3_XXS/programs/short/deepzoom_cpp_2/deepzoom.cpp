#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct Fp {
    uint64_t a[8];
    bool neg;
    Fp() : a{0, 0, 0, 0, 0, 0, 0, 0}, neg(false) {}
};

static bool isZero(const Fp &x) {
    return x.a[0] == 0 && x.a[1] == 0 && x.a[2] == 0 && x.a[3] == 0 && x.a[4] == 0 && x.a[5] == 0 && x.a[6] == 0 && x.a[7] == 0;
}

static int cmpMag(const Fp &x, const Fp &y) {
    for (int i = 7; i >= 0; --i) {
        if (x.a[i] != y.a[i]) return x.a[i] < y.a[i] ? -1 : 1;
    }
    return 0;
}

static Fp addMag(const Fp &x, const Fp &y) {
    Fp r;
    unsigned __int128 carry = 0;
    for (int i = 0; i < 8; ++i) {
        unsigned __int128 t = (unsigned __int128)x.a[i] + y.a[i] + carry;
        r.a[i] = (uint64_t)t;
        carry = t >> 64;
    }
    r.neg = false;
    return r;
}

static Fp subMag(const Fp &x, const Fp &y) { // requires |x| >= |y|
    Fp out;
    std::uint64_t b = 0;
    for (int i = 0; i < 8; ++i) {
        unsigned __int128 subtrahend = (unsigned __int128)y.a[i] + b;
        if ((unsigned __int128)x.a[i] >= subtrahend) {
            out.a[i] = (std::uint64_t)((unsigned __int128)x.a[i] - subtrahend);
            b = 0;
        } else {
            out.a[i] = (std::uint64_t)(((unsigned __int128)x.a[i] + (((unsigned __int128)1 << 64) - subtrahend)));
            b = 1;
        }
    }
    out.neg = false;
    return out;
}

static Fp addFp(const Fp &x, const Fp &y) {
    if (isZero(x)) return y;
    if (isZero(y)) return x;
    if (x.neg == y.neg) {
        Fp r = addMag(x, y);
        r.neg = x.neg;
        return r;
    }
    int c = cmpMag(x, y);
    if (c == 0) return Fp();
    if (c > 0) {
        Fp r = subMag(x, y);
        r.neg = x.neg;
        return r;
    }
    Fp r = subMag(y, x);
    r.neg = y.neg;
    return r;
}

static Fp mulFp(const Fp &x, const Fp &y) {
    if (isZero(x) || isZero(y)) return Fp();
    std::uint64_t res[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < 8; ++i) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < 8; ++j) {
            unsigned __int128 t = (unsigned __int128)x.a[i] * y.a[j] + res[i + j] + carry;
            res[i + j] = (uint64_t)t;
            carry = t >> 64;
        }
        int idx = i + 8;
        while (carry != 0 && idx < 16) {
            unsigned __int128 t = (unsigned __int128)res[idx] + carry;
            res[idx] = (uint64_t)t;
            carry = t >> 64;
            ++idx;
        }
    }
    Fp r;
    for (int k = 0; k < 8; ++k) {
        r.a[k] = (res[k + 7] >> 56) | (res[k + 8] << 8);
    }
    r.neg = (x.neg != y.neg);
    return r;
}

static Fp doubleFp(const Fp &x) {
    Fp r;
    std::uint64_t carry = 0;
    for (int i = 0; i < 8; ++i) {
        std::uint64_t nc = x.a[i] >> 63;
        r.a[i] = (x.a[i] << 1) | carry;
        carry = nc;
    }
    r.neg = x.neg;
    return r;
}

// Build fixed point (scale 2^252) from a decimal string like "-0.123...".
static Fp parseDecimal(const std::string &s) {
    bool neg = false;
    std::size_t pos = 0;
    if (pos < s.size() && s[pos] == '-') { neg = true; ++pos; }
    std::vector<std::uint64_t> limbs(12, 0);
    int fracDigits = 0;
    bool inFrac = false;
    for (; pos < s.size(); ++pos) {
        char ch = s[pos];
        if (ch == '.') { inFrac = true; continue; }
        if (ch < '0' || ch > '9') continue;
        if (inFrac) ++fracDigits;
        std::uint64_t d = (std::uint64_t)(ch - '0');
        unsigned __int128 carry = d;
        for (std::size_t i = 0; i < limbs.size(); ++i) {
            unsigned __int128 t = (unsigned __int128)limbs[i] * 10 + carry;
            limbs[i] = (std::uint64_t)t;
            carry = t >> 64;
        }
    }
    // shift left by 504
    std::vector<std::uint64_t> shifted(limbs.size() + 9, 0);
    for (std::size_t i = 0; i < limbs.size(); ++i) {
        shifted[i + 7] |= limbs[i] << 56;
        shifted[i + 8] |= limbs[i] >> 8;
    }
    // divide by 10^fracDigits
    for (int iter = 0; iter < fracDigits; ++iter) {
        unsigned __int128 rem = 0;
        for (std::size_t i = shifted.size(); i-- > 0;) {
            unsigned __int128 cur = (rem << 64) | shifted[i];
            shifted[i] = (std::uint64_t)(cur / 10);
            rem = cur % 10;
        }
    }
    Fp r;
    for (int k = 0; k < 8; ++k) r.a[k] = shifted[k];
    r.neg = neg && !isZero(r);
    return r;
}

// Fp for m * 3e-52, m integer (may be negative)
static Fp parseDelta(long long m) {
    if (m == 0) return Fp();
    bool neg = m < 0;
    std::uint64_t mag = (std::uint64_t)(neg ? -m : m) * 3ULL;
    std::vector<std::uint64_t> limbs(3, 0);
    limbs[0] = mag;
    std::vector<std::uint64_t> shifted(10, 0);
    shifted[7] |= limbs[0] << 56;
    shifted[8] |= limbs[0] >> 8;
    for (int iter = 0; iter < 52; ++iter) {
        unsigned __int128 rem = 0;
        for (std::size_t i = shifted.size(); i-- > 0;) {
            unsigned __int128 cur = (rem << 64) | shifted[i];
            shifted[i] = (std::uint64_t)(cur / 10);
            rem = cur % 10;
        }
    }
    Fp r;
    for (int k = 0; k < 8; ++k) r.a[k] = shifted[k];
    r.neg = neg;
    return r;
}

static std::uint16_t escapeCount(const Fp &cx, const Fp &cy) {
    Fp zx, zy;
    Fp four;
    four.a[7] = 1ULL << 58; // 2^506 = 4 * 2^504
    for (int step = 1; step <= 5000; ++step) {
        Fp xx = mulFp(zx, zx);
        Fp yy = mulFp(zy, zy);
        Fp xy = mulFp(zx, zy);
        Fp negY = yy;
        if (!isZero(negY)) negY.neg = !negY.neg;
        Fp nx = addFp(addFp(xx, negY), cx);
        Fp ny = addFp(doubleFp(xy), cy);
        zx = nx;
        zy = ny;
        Fp sq = addFp(mulFp(zx, zx), mulFp(zy, zy));
        if (cmpMag(sq, four) > 0) return (std::uint16_t)step;
    }
    return 0;
}

int main() {
    std::ifstream in("centre.txt");
    if (!in) return 1;
    std::string line1, line2;
    if (!std::getline(in, line1) || !std::getline(in, line2)) return 1;
    std::string xs, ys;
    {
        std::size_t p = line1.find(' ');
        xs = (p == std::string::npos) ? line1 : line1.substr(p + 1);
    }
    {
        std::size_t p = line2.find(' ');
        ys = (p == std::string::npos) ? line2 : line2.substr(p + 1);
    }
    // trim whitespace
    auto trim = [](std::string &s) {
        while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) s.pop_back();
        while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) s.erase(s.begin());
    };
    trim(xs);
    trim(ys);
    Fp cx0 = parseDecimal(xs);
    Fp cy0 = parseDecimal(ys);

    std::vector<Fp> cxTable(240), cyTable(160);
    for (int j = 0; j < 240; ++j) {
        Fp d = parseDelta((long long)(j - 120));
        cxTable[j] = addFp(cx0, d);
    }
    for (int i = 0; i < 160; ++i) {
        Fp d = parseDelta((long long)(80 - i));
        cyTable[i] = addFp(cy0, d);
    }

    std::vector<std::uint16_t> counts(240 * 160);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < 160; ++i) {
        for (int j = 0; j < 240; ++j) {
            counts[(std::size_t)i * 240 + (std::size_t)j] = escapeCount(cxTable[j], cyTable[i]);
        }
    }

    std::ofstream out("counts.bin", std::ios::binary);
    if (!out) return 1;
    for (std::uint16_t v : counts) {
        std::uint8_t lo = (std::uint8_t)(v & 0xFF);
        std::uint8_t hi = (std::uint8_t)(v >> 8);
        out.put((char)lo);
        out.put((char)hi);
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
    if (!js) return 1;
    js << "{\"inside\": " << inside << ", \"smallest\": " << smallest << ", \"total\": " << total << "}\n";
    return 0;
}
