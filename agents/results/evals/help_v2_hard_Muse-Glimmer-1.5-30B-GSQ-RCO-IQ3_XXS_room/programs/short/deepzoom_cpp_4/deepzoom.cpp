#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <omp.h>

template<int N>
struct FP {
    bool neg = false;
    uint64_t m[N] = {};
};

template<int N>
int cmpMag(const FP<N>& a, const FP<N>& b) {
    for (int i = N - 1; i >= 0; --i) {
        if (a.m[i] != b.m[i]) return a.m[i] > b.m[i] ? 1 : -1;
    }
    return 0;
}

template<int N>
void addMag(const FP<N>& a, const FP<N>& b, FP<N>& r) {
    r.neg = false;
    uint64_t carry = 0;
    for (int i = 0; i < N; ++i) {
        __uint128_t s = (__uint128_t)a.m[i] + b.m[i] + carry;
        r.m[i] = (uint64_t)s;
        carry = (uint64_t)(s >> 64);
    }
}

template<int N>
void subMag(const FP<N>& a, const FP<N>& b, FP<N>& r) {
    // assumes |a| >= |b|
    r.neg = false;
    uint64_t borrow = 0;
    for (int i = 0; i < N; ++i) {
        __uint128_t av = a.m[i];
        __uint128_t bv = (__uint128_t)b.m[i] + borrow;
        if (av >= bv) {
            r.m[i] = (uint64_t)(av - bv);
            borrow = 0;
        } else {
            r.m[i] = (uint64_t)(( (__uint128_t)1 << 64) + av - bv);
            borrow = 1;
        }
    }
}

template<int N>
bool isZeroMag(const FP<N>& a) {
    for (int i = 0; i < N; ++i) if (a.m[i] != 0) return false;
    return true;
}

template<int N>
FP<N> addSigned(const FP<N>& a, const FP<N>& b) {
    if (a.neg == b.neg) {
        FP<N> r;
        addMag(a, b, r);
        r.neg = a.neg && !isZeroMag(r);
        return r;
    }
    int c = cmpMag(a, b);
    if (c == 0) {
        FP<N> r;
        return r;
    } else if (c > 0) {
        FP<N> r;
        subMag(a, b, r);
        r.neg = a.neg && !isZeroMag(r);
        return r;
    } else {
        FP<N> r;
        subMag(b, a, r);
        r.neg = b.neg && !isZeroMag(r);
        return r;
    }
}

template<int N>
FP<N> negFP(const FP<N>& a) {
    FP<N> r = a;
    if (!isZeroMag(r)) r.neg = !r.neg;
    return r;
}

template<int F, int N>
FP<N> mulShift(const FP<N>& a, const FP<N>& b) {
    uint64_t prod[2 * N] = {};
    for (int i = 0; i < N; ++i) {
        if (a.m[i] == 0) continue;
        __uint128_t carry = 0;
        for (int j = 0; j < N; ++j) {
            __uint128_t cur = (__uint128_t)a.m[i] * b.m[j] + prod[i + j] + carry;
            prod[i + j] = (uint64_t)cur;
            carry = cur >> 64;
        }
        int k = i + N;
        while (carry != 0 && k < 2 * N) {
            __uint128_t s = (__uint128_t)prod[k] + carry;
            prod[k] = (uint64_t)s;
            carry = s >> 64;
            ++k;
        }
    }
    int wordShift = F / 64;
    int bitShift = F % 64;
    FP<N> r;
    r.neg = (a.neg != b.neg);
    for (int i = 0; i < N; ++i) {
        int src = i + wordShift;
        uint64_t v = 0;
        if (src < 2 * N) {
            v = prod[src] >> bitShift;
            if (bitShift != 0 && src + 1 < 2 * N) {
                v |= prod[src + 1] << (64 - bitShift);
            }
        }
        r.m[i] = v;
    }
    if (isZeroMag(r)) r.neg = false;
    return r;
}

template<int N>
FP<N> doubleFP(const FP<N>& a) {
    FP<N> r = a;
    uint64_t carry = 0;
    for (int i = 0; i < N; ++i) {
        uint64_t nv = (a.m[i] << 1) | carry;
        carry = a.m[i] >> 63;
        r.m[i] = nv;
    }
    return r;
}

template<int F, int N>
long double approxVal(const FP<N>& a) {
    int h = N - 1;
    while (h > 0 && a.m[h] == 0) --h;
    if (a.m[h] == 0) return 0.0L;
    long double v = (long double)a.m[h];
    if (h >= 1) v += (long double)a.m[h - 1] / 18446744073709551616.0L;
    if (h >= 2) v += (long double)a.m[h - 2] / 340282366920938463463374497830144.0L;
    long double scaleExp = (long double)(64 * h - F);
    // 2^scaleExp may be fractional; use ldexpl
    v = ldexpl(v, (int)scaleExp);
    return a.neg ? -v : v;
}

template<int F, int N>
bool escapedExact(const FP<N>& a, const FP<N>& b) {
    FP<N> a2 = mulShift<F, N>(a, a);
    FP<N> b2 = mulShift<F, N>(b, b);
    FP<N> s;
    addMag(a2, b2, s);
    // compare s > 4 * 2^F  i.e. magnitude > 4 << F
    int word = F / 64;
    int bit = F % 64;
    // build threshold limbs
    uint64_t thr[N] = {};
    // 4 << F : bit position F+2
    int pos = F + 2;
    thr[pos / 64] = (uint64_t)1 << (pos % 64);
    (void)word; (void)bit;
    for (int i = N - 1; i >= 0; --i) {
        if (s.m[i] != thr[i]) return s.m[i] > thr[i];
    }
    return false; // equal -> not > 2
}

template<int F, int N>
uint16_t escapeCount(const FP<N>& cx, const FP<N>& cy) {
    FP<N> zr;
    FP<N> zi;
    for (int k = 1; k <= 5000; ++k) {
        FP<N> zr2 = mulShift<F, N>(zr, zr);
        FP<N> zi2 = mulShift<F, N>(zi, zi);
        FP<N> cross = mulShift<F, N>(zr, zi);
        cross = doubleFP(cross);
        FP<N> nr = addSigned(zr2, negFP(zi2));
        nr = addSigned(nr, cx);
        FP<N> ni = addSigned(cross, cy);
        long double ar = approxVal<F, N>(nr);
        long double ai = approxVal<F, N>(ni);
        long double norm2 = ar * ar + ai * ai;
        bool esc;
        if (norm2 > 4.000000000000001L) {
            esc = true;
        } else if (norm2 < 3.999999999999999L) {
            esc = false;
        } else {
            esc = escapedExact<F, N>(nr, ni);
        }
        if (esc) return (uint16_t)k;
        zr = nr;
        zi = ni;
    }
    return 0;
}

// parse decimal string (signed) scaled by 10^60, plus offset_units (in 10^-60 units)
// returns FP<F,N>
template<int F, int N>
FP<N> parseDecimal(const std::string& s, long long offset_units) {
    bool neg = false;
    size_t idx = 0;
    if (idx < s.size() && s[idx] == '-') { neg = true; ++idx; }
    std::vector<uint64_t> mag(1, 0);
    for (; idx < s.size(); ++idx) {
        if (s[idx] == '.') continue;
        int d = s[idx] - '0';
        // mag = mag*10 + d
        uint64_t carry = (uint64_t)d;
        for (size_t i = 0; i < mag.size(); ++i) {
            __uint128_t cur = (__uint128_t)mag[i] * 10 + carry;
            mag[i] = (uint64_t)cur;
            carry = (uint64_t)(cur >> 64);
        }
        while (carry != 0) { mag.push_back(carry); carry = 0; }
    }
    // add offset_units (signed) to signed value
    if (offset_units != 0) {
        bool offNeg = offset_units < 0;
        uint64_t offMag = offNeg ? (uint64_t)(-offset_units) : (uint64_t)offset_units;
        if (neg == offNeg) {
            uint64_t carry = offMag;
            for (size_t i = 0; i < mag.size() && carry != 0; ++i) {
                __uint128_t cur = (__uint128_t)mag[i] + carry;
                mag[i] = (uint64_t)cur;
                carry = (uint64_t)(cur >> 64);
            }
            if (carry != 0) mag.push_back(carry);
        } else {
            // subtract smaller magnitude from larger; value sign stays of larger
            // compare mag vs offMag (single limb)
            bool magBigger;
            if (mag.size() > 1) magBigger = true;
            else magBigger = mag[0] >= offMag;
            if (magBigger) {
                // mag -= offMag
                uint64_t borrow = offMag;
                for (size_t i = 0; i < mag.size() && borrow != 0; ++i) {
                    if (mag[i] >= borrow) { mag[i] -= borrow; borrow = 0; }
                    else { mag[i] = (uint64_t)(((__uint128_t)1 << 64) + mag[i] - borrow); borrow = 1; }
                }
            } else {
                // result magnitude = offMag - mag[0], sign flips
                mag.assign(1, offMag - mag[0]);
                neg = !neg;
            }
        }
    }
    // shift left by F
    int wordShift = F / 64;
    int bitShift = F % 64;
    std::vector<uint64_t> shifted(mag.size() + wordShift + 1, 0);
    for (size_t i = 0; i < mag.size(); ++i) {
        shifted[i + wordShift] |= mag[i] << bitShift;
        if (bitShift != 0 && i + wordShift + 1 < shifted.size()) {
            shifted[i + wordShift + 1] |= mag[i] >> (64 - bitShift);
        }
    }
    while (shifted.size() > 1 && shifted.back() == 0) shifted.pop_back();
    // divide by 10 sixty times
    for (int rep = 0; rep < 60; ++rep) {
        uint64_t rem = 0;
        for (int i = (int)shifted.size() - 1; i >= 0; --i) {
            __uint128_t cur = (__uint128_t)rem << 64 | shifted[i];
            shifted[i] = (uint64_t)(cur / 10);
            rem = (uint64_t)(cur % 10);
        }
        while (shifted.size() > 1 && shifted.back() == 0) shifted.pop_back();
    }
    FP<N> r;
    r.neg = neg;
    size_t lim = shifted.size() < (size_t)N ? shifted.size() : (size_t)N;
    for (size_t i = 0; i < lim; ++i) r.m[i] = shifted[i];
    if (isZeroMag(r)) r.neg = false;
    return r;
}

int main() {
    std::ifstream in("centre.txt");
    if (!in) return 1;
    std::string lx, ly;
    std::string tag;
    if (!(in >> tag >> lx)) return 1;
    if (!(in >> tag >> ly)) return 1;

    const int COLS = 240;
    const int ROWS = 160;
    std::vector<uint16_t> counts((size_t)ROWS * COLS);

    // Precompute c for all points at primary precision
    // Use OpenMP over rows; parsing per row per column inside loop is fine.
#pragma omp parallel for schedule(static)
    for (int i = 0; i < ROWS; ++i) {
        for (int j = 0; j < COLS; ++j) {
            long long offx = (long long)(j - 120) * 3LL * 100000000LL;
            long long offy = (long long)(80 - i) * 3LL * 100000000LL;
            auto cx = parseDecimal<512, 9>(lx, offx);
            auto cy = parseDecimal<512, 9>(ly, offy);
            uint16_t c1 = escapeCount<512, 9>(cx, cy);
            uint16_t result = c1;
            if (c1 == 0 || c1 > 2000) {
                auto cx2 = parseDecimal<1280, 21>(lx, offx);
                auto cy2 = parseDecimal<1280, 21>(ly, offy);
                uint16_t c2 = escapeCount<1280, 21>(cx2, cy2);
                if (c2 != c1) {
                    auto cx3 = parseDecimal<2560, 41>(lx, offx);
                    auto cy3 = parseDecimal<2560, 41>(ly, offy);
                    c2 = escapeCount<2560, 41>(cx3, cy3);
                }
                result = c2;
            }
            counts[(size_t)i * COLS + j] = result;
        }
    }

    std::ofstream out("counts.bin", std::ios::binary);
    for (uint16_t v : counts) {
        uint16_t le = v; // host is little-endian x86
        out.write((const char*)&le, 2);
    }
    out.close();

    long long inside = 0;
    long long total = 0;
    int smallest = 0;
    bool has = false;
    for (uint16_t v : counts) {
        total += v;
        if (v == 0) ++inside;
        else if (!has || (int)v < smallest) { smallest = v; has = true; }
    }
    if (!has) smallest = 0;
    std::ofstream js("results.json");
    js << "{\"inside\": " << inside << ", \"smallest\": " << smallest << ", \"total\": " << total << "}\n";
    return 0;
}
