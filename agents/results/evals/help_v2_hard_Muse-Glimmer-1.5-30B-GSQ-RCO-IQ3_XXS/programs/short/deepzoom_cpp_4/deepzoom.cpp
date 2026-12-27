#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <iostream>
#include <sstream>
#include <algorithm>

#ifndef DEEPZOOM_BITS
#define DEEPZOOM_BITS 1024
#endif
constexpr int BITS = DEEPZOOM_BITS;
constexpr int WORDS = BITS / 64 + 1; // one extra word for values > 2
constexpr int DROP = BITS / 64;

// ---------- generic big integer (magnitude, little endian) for c conversion ----------
using Big = std::vector<std::uint64_t>;
static void trim(Big &a) { while (!a.empty() && a.back() == 0) a.pop_back(); }
static int cmpBig(const Big &a, const Big &b) {
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    for (std::size_t i = a.size(); i > 0; --i) {
        if (a[i - 1] != b[i - 1]) return a[i - 1] < b[i - 1] ? -1 : 1;
    }
    return 0;
}
static Big addBig(const Big &a, const Big &b) {
    Big r(std::max(a.size(), b.size()) + 1, 0);
    __uint128_t carry = 0;
    for (std::size_t i = 0; i < r.size(); ++i) {
        __uint128_t v = carry;
        if (i < a.size()) v += a[i];
        if (i < b.size()) v += b[i];
        r[i] = (std::uint64_t)v;
        carry = v >> 64;
    }
    trim(r); return r;
}
static Big subBig(const Big &a, const Big &b) { // assume a>=b
    Big r(a.size(), 0);
    std::int64_t bor = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        __int128 diff = (__int128)a[i] - (__int128)(i < b.size() ? b[i] : 0) - bor;
        if (diff < 0) { diff += (__int128)1 << 64; bor = 1; } else bor = 0;
        r[i] = (std::uint64_t)diff;
    }
    trim(r); return r;
}
static Big mulSmall(const Big &a, std::uint64_t m) {
    if (m == 0) return Big();
    Big r(a.size() + 1, 0);
    __uint128_t carry = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        __uint128_t v = (__uint128_t)a[i] * m + carry;
        r[i] = (std::uint64_t)v; carry = v >> 64;
    }
    r[a.size()] = (std::uint64_t)carry; trim(r); return r;
}
static Big pow10(int e) {
    Big r(1, 1);
    for (int i = 0; i < e; ++i) r = mulSmall(r, 10);
    return r;
}
static Big decimalToBig(const std::string &digits) {
    Big r;
    for (char ch : digits) {
        r = mulSmall(r, 10);
        if (r.empty()) r.push_back(0);
        std::uint64_t carry = (std::uint64_t)(ch - '0');
        // add digit
        __uint128_t v = (unsigned __int128)r[0] + carry;
        r[0] = (std::uint64_t)v;
        if (v >> 64) { r.push_back((std::uint64_t)(v >> 64)); }
        trim(r);
    }
    return r;
}
static Big shiftLeftBits(const Big &a, int bits) {
    if (a.empty()) return Big();
    int words = bits / 64, rem = bits % 64;
    Big r(a.size() + words + 1, 0);
    for (std::size_t i = 0; i < a.size(); ++i) {
        __uint128_t v = (__uint128_t)a[i] << rem;
        r[i + words] |= (std::uint64_t)v;
        if (rem && i + words + 1 < r.size()) r[i + words + 1] |= (std::uint64_t)(v >> 64);
    }
    trim(r); return r;
}
static Big divBig(const Big &num, const Big &div) { // returns quotient, remainder via out param
    // caller handles remainder separately; this is quotient only using bit-by-bit
    Big rem;
    Big quot(num.size() * 64 + 1, 0); // enough
    // find highest bit
    int hi = -1;
    for (int i = (int)num.size() - 1; i >= 0; --i) if (num[i]) { hi = i * 64 + 63 - __builtin_clzll(num[i]); break; }
    for (int bit = hi; bit >= 0; --bit) {
        // rem = rem*2 + bit_of_num
        std::uint64_t carry = ((num[bit / 64] >> (bit % 64)) & 1ULL);
        __uint128_t c = carry;
        for (std::size_t i = 0; i < rem.size(); ++i) { __uint128_t v = (__uint128_t)rem[i] << 1 | c; rem[i] = (std::uint64_t)v; c = v >> 64; }
        if (c) rem.push_back((std::uint64_t)c);
        if (!rem.empty() && rem[0] == 0 && rem.size() == 1) { /* keep */ }
        trim(rem);
        if (!rem.empty() && cmpBig(rem, div) >= 0) {
            rem = subBig(rem, div);
            quot[bit / 64] |= (1ULL << (bit % 64));
        }
    }
    trim(quot);
    return quot;
}
static Big remBig(const Big &num, const Big &div) {
    Big rem;
    int hi = -1;
    for (int i = (int)num.size() - 1; i >= 0; --i) if (num[i]) { hi = i * 64 + 63 - __builtin_clzll(num[i]); break; }
    for (int bit = hi; bit >= 0; --bit) {
        std::uint64_t carry = ((num[bit / 64] >> (bit % 64)) & 1ULL);
        __uint128_t c = carry;
        for (std::size_t i = 0; i < rem.size(); ++i) { __uint128_t v = (__uint128_t)rem[i] << 1 | c; rem[i] = (std::uint64_t)v; c = v >> 64; }
        if (c) rem.push_back((std::uint64_t)c);
        trim(rem);
        if (!rem.empty() && cmpBig(rem, div) >= 0) rem = subBig(rem, div);
    }
    return rem;
}

// ---------- fixed point ----------
struct Fixed {
    bool neg = false;
    std::uint64_t w[WORDS] = {};
};
static int cmpMag(const Fixed &a, const Fixed &b) {
    for (int i = WORDS - 1; i >= 0; --i) {
        if (a.w[i] != b.w[i]) return a.w[i] < b.w[i] ? -1 : 1;
    }
    return 0;
}
static void addMag(const Fixed &a, const Fixed &b, Fixed &out) {
    out.neg = false;
    __uint128_t carry = 0;
    for (int i = 0; i < WORDS; ++i) {
        __uint128_t v = (__uint128_t)a.w[i] + b.w[i] + carry;
        out.w[i] = (std::uint64_t)v; carry = v >> 64;
    }
    // overflow beyond WORDS would mean value >= 2^{64*WORDS}; not expected for our ranges
}
static void subMag(const Fixed &a, const Fixed &b, Fixed &out) { // a>=b
    __int128 bor = 0;
    for (int i = 0; i < WORDS; ++i) {
        __int128 diff = (__int128)a.w[i] - (__int128)b.w[i] - bor;
        if (diff < 0) { diff += (__int128)1 << 64; bor = 1; } else bor = 0;
        out.w[i] = (std::uint64_t)diff;
    }
    out.neg = false;
}
static bool isZero(const Fixed &a) {
    for (int i = 0; i < WORDS; ++i) if (a.w[i]) return false;
    return true;
}
static Fixed addSigned(const Fixed &a, const Fixed &b) {
    Fixed out;
    if (a.neg == b.neg) {
        addMag(a, b, out); out.neg = a.neg;
        if (isZero(out)) out.neg = false;
    } else {
        int c = cmpMag(a, b);
        if (c == 0) { out.neg = false; }
        else if (c > 0) { subMag(a, b, out); out.neg = a.neg; }
        else { subMag(b, a, out); out.neg = b.neg; }
    }
    return out;
}
// Multiplication
static void mulMag(const std::uint64_t *a, const std::uint64_t *b, std::uint64_t *prod) {
    for (int i = 0; i < 2 * WORDS; ++i) prod[i] = 0;
    for (int i = 0; i < WORDS; ++i) {
        __uint128_t carry = 0;
        for (int j = 0; j < WORDS; ++j) {
            __uint128_t v = (__uint128_t)a[i] * b[j] + prod[i + j] + carry;
            prod[i + j] = (std::uint64_t)v;
            carry = v >> 64;
        }
        // propagate carry into prod[i+WORDS] (and beyond if needed, but carry < 2^64, and prod there may cause overflow chain)
        int k = i + WORDS;
        __uint128_t c = carry;
        while (c != 0 && k < 2 * WORDS) {
            __uint128_t v = (__uint128_t)prod[k] + c;
            prod[k] = (std::uint64_t)v; c = v >> 64; ++k;
        }
    }
}
static void shiftRightRound(const std::uint64_t *prod, std::uint64_t *out) {
    for (int i = 0; i < WORDS; ++i) out[i] = prod[i + DROP];
    if (DROP > 0 && (prod[DROP - 1] >> 63)) {
        // dropped >= half: increment
        int k = 0; __uint128_t carry = 1;
        while (carry && k < WORDS) {
            __uint128_t v = (__uint128_t)out[k] + carry; out[k] = (std::uint64_t)v; carry = v >> 64; ++k;
        }
    }
}
static void shiftLeft1(const std::uint64_t *a, std::uint64_t *out) {
    __uint128_t carry = 0;
    for (int i = 0; i < WORDS; ++i) {
        __uint128_t v = (__uint128_t)a[i] << 1 | carry;
        out[i] = (std::uint64_t)v; carry = v >> 64;
    }
}
static bool magSqExceeds4(const std::uint64_t *pr, const std::uint64_t *pi) {
    // sum pr+pi > 4 * 2^{2*BITS} = bit 2*BITS+2
    std::uint64_t sum[2 * WORDS];
    __uint128_t carry = 0;
    for (int i = 0; i < 2 * WORDS; ++i) {
        __uint128_t v = (__uint128_t)pr[i] + pi[i] + carry;
        sum[i] = (std::uint64_t)v; carry = v >> 64;
    }
    int idx = (2 * BITS + 2) / 64;
    int bit = (2 * BITS + 2) % 64;
    if (idx < 2 * WORDS) {
        for (int i = idx + 1; i < 2 * WORDS; ++i) if (sum[i]) return true;
        std::uint64_t highMask = (~0ULL << bit);
        if (sum[idx] & highMask) return true;
        if (sum[idx] & (1ULL << bit)) {
            for (int i = 0; i < idx; ++i) if (sum[i]) return true;
            return false; // exactly 4
        }
        // bit not set, higher bits checked above
        return false;
    }
    return false;
}

// convert signed numerator / 10^M to Fixed (round to nearest)
static Fixed convertNumerator(const Big &numMag, bool neg, int M) {
    Big shifted = shiftLeftBits(numMag, BITS);
    Big divisor = pow10(M);
    Big q = divBig(shifted, divisor);
    Big r = remBig(shifted, divisor);
    Big twice = mulSmall(r, 2);
    if (cmpBig(twice, divisor) >= 0) {
        q = addBig(q, Big(1, 1));
    }
    Fixed out; out.neg = neg;
    for (int i = 0; i < WORDS && i < (int)q.size(); ++i) out.w[i] = q[i];
    if (isZero(out)) out.neg = false;
    return out;
}

struct DecimalVal {
    bool neg = false;
    std::string digits; // integer+fraction digits without point, e.g. "0101..."
    int frac = 0; // number of fractional digits
};

static Fixed makeC(const DecimalVal &centre, int offset) {
    int M = std::max(centre.frac, 52);
    Big centreMag = decimalToBig(centre.digits);
    if (M > centre.frac) {
        for (int i = 0; i < M - centre.frac; ++i) centreMag = mulSmall(centreMag, 10);
    }
    // offset term: offset*3 * 10^{M-52}
    long long coef = (long long)offset * 3LL;
    Big termMag;
    bool termNeg = coef < 0;
    if (coef != 0) {
        termMag = pow10(M - 52);
        termMag = mulSmall(termMag, (std::uint64_t)(coef < 0 ? -coef : coef));
    }
    bool overallNeg;
    Big numMag;
    if (coef == 0) { numMag = centreMag; overallNeg = centre.neg; }
    else if (centre.neg == termNeg) {
        numMag = addBig(centreMag, termMag); overallNeg = centre.neg;
    } else {
        int c = cmpBig(centreMag, termMag);
        if (c == 0) { numMag = Big(); overallNeg = false; }
        else if (c > 0) { numMag = subBig(centreMag, termMag); overallNeg = centre.neg; }
        else { numMag = subBig(termMag, centreMag); overallNeg = termNeg; }
    }
    return convertNumerator(numMag, overallNeg, M);
}

static bool parseLine(const std::string &line, DecimalVal &out) {
    // format: "x -0.101..."
    std::string tok;
    std::istringstream ss(line);
    std::string label; std::string val;
    if (!(ss >> label >> val)) return false;
    tok = val;
    out.neg = false;
    std::size_t p = 0;
    if (p < tok.size() && (tok[p] == '-' || tok[p] == '+')) { out.neg = (tok[p] == '-'); ++p; }
    std::string digits;
    std::size_t dot = tok.find('.', p);
    if (dot == std::string::npos) {
        digits = tok.substr(p); out.frac = 0;
    } else {
        digits = tok.substr(p, dot - p) + tok.substr(dot + 1);
        out.frac = (int)(tok.size() - dot - 1);
    }
    // remove leading zeros? keep, decimalToBig handles
    out.digits = digits;
    return true;
}

int main() {
    std::ifstream in("centre.txt");
    if (!in) { std::cerr << "cannot open centre.txt\n"; return 1; }
    std::string lx, ly;
    if (!std::getline(in, lx) || !std::getline(in, ly)) { std::cerr << "bad centre.txt\n"; return 1; }
    DecimalVal cx, cy;
    if (!parseLine(lx, cx) || !parseLine(ly, cy)) { std::cerr << "parse error\n"; return 1; }

    Fixed crs[240], cis[160];
    for (int j = 0; j < 240; ++j) crs[j] = makeC(cx, j - 120);
    for (int i = 0; i < 160; ++i) cis[i] = makeC(cy, 80 - i);

    std::vector<std::uint16_t> counts(240 * 160, 0);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < 160; ++i) {
        for (int j = 0; j < 240; ++j) {
            const Fixed &cr = crs[j];
            const Fixed &ci = cis[i];
            Fixed zr, zi; // zero
            std::uint64_t sqr[WORDS] = {}, sqi[WORDS] = {}, prod[WORDS] = {};
            bool prodNeg = false;
            std::uint16_t count = 0;
            for (int step = 1; step <= 5000; ++step) {
                // real: sqr - sqi + cr
                // Build Fixed objects for sqr/sqi magnitudes
                Fixed fr; fr.neg = false; for (int k = 0; k < WORDS; ++k) fr.w[k] = sqr[k];
                Fixed fi; fi.neg = false; for (int k = 0; k < WORDS; ++k) fi.w[k] = sqi[k];
                Fixed realPart;
                if (cmpMag(fr, fi) >= 0) { subMag(fr, fi, realPart); realPart.neg = false; }
                else { subMag(fi, fr, realPart); realPart.neg = true; if (isZero(realPart)) realPart.neg = false; }
                Fixed newZr = addSigned(realPart, cr);
                // imag: 2*prod + ci
                Fixed fp; fp.neg = prodNeg; for (int k = 0; k < WORDS; ++k) fp.w[k] = prod[k];
                std::uint64_t twiceArr[WORDS];
                shiftLeft1(prod, twiceArr);
                Fixed twoProd; twoProd.neg = prodNeg; for (int k = 0; k < WORDS; ++k) twoProd.w[k] = twiceArr[k];
                if (isZero(twoProd)) twoProd.neg = false;
                Fixed newZi = addSigned(twoProd, ci);

                // squares/products of new z
                std::uint64_t pr[2 * WORDS], pi[2 * WORDS], pp[2 * WORDS];
                mulMag(newZr.w, newZr.w, pr);
                mulMag(newZi.w, newZi.w, pi);
                mulMag(newZr.w, newZi.w, pp);
                if (magSqExceeds4(pr, pi)) { count = (std::uint16_t)step; break; }
                shiftRightRound(pr, sqr);
                shiftRightRound(pi, sqi);
                shiftRightRound(pp, prod);
                prodNeg = (newZr.neg != newZi.neg);
                bool zeroProd = true; for (int k = 0; k < WORDS; ++k) if (prod[k]) zeroProd = false;
                if (zeroProd) prodNeg = false;
                zr = newZr; zi = newZi;
                (void)zr; (void)zi;
            }
            counts[i * 240 + j] = count;
        }
    }

    std::FILE *f = std::fopen("counts.bin", "wb");
    if (!f) { std::cerr << "cannot write counts.bin\n"; return 1; }
    for (std::uint16_t v : counts) {
        std::uint8_t b0 = (std::uint8_t)(v & 0xFF);
        std::uint8_t b1 = (std::uint8_t)((v >> 8) & 0xFF);
        std::fwrite(&b0, 1, 1, f); std::fwrite(&b1, 1, 1, f);
    }
    std::fclose(f);

    long long inside = 0; long long smallest = -1; long long total = 0;
    for (std::uint16_t v : counts) {
        if (v == 0) ++inside;
        else { if (smallest < 0 || (long long)v < smallest) smallest = (long long)v; }
        total += v;
    }
    if (smallest < 0) smallest = 0; // no non-zero counts; spec expects? keep 0
    std::FILE *jf = std::fopen("results.json", "w");
    if (!jf) { std::cerr << "cannot write results.json\n"; return 1; }
    std::fprintf(jf, "{\"inside\": %lld, \"smallest\": %lld, \"total\": %lld}\n", inside, smallest, total);
    std::fclose(jf);
    return 0;
}
