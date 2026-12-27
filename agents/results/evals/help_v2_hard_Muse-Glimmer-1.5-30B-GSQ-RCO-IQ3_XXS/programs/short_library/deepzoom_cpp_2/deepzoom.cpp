#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <sstream>
#include <vector>
#include <omp.h>
#include <cmath>

template<int L>
struct Fixed {
    bool neg = false;
    uint32_t a[L] = {};
};

template<int L>
static void addMag(const Fixed<L>& a, const Fixed<L>& b, Fixed<L>& out) {
    uint64_t carry = 0;
    for (int i = 0; i < L; ++i) {
        uint64_t s = (uint64_t)a.a[i] + b.a[i] + carry;
        out.a[i] = (uint32_t)s;
        carry = s >> 32;
    }
    out.neg = false;
}
template<int L>
static int cmpMag(const Fixed<L>& a, const Fixed<L>& b) {
    for (int i = L - 1; i >= 0; --i) {
        if (a.a[i] != b.a[i]) return a.a[i] > b.a[i] ? 1 : -1;
    }
    return 0;
}
template<int L>
static void subMag(const Fixed<L>& big, const Fixed<L>& small, Fixed<L>& out) {
    uint64_t borrow = 0;
    for (int i = 0; i < L; ++i) {
        uint64_t v = (uint64_t)big.a[i] - borrow - small.a[i];
        out.a[i] = (uint32_t)v;
        borrow = (v >> 32) & 1ULL; // v wraps: check underflow via unsigned compare
        // Actually borrow detection: if big.a[i] < borrow+small.a[i]
        borrow = ((uint64_t)big.a[i] < borrow + (uint64_t)small.a[i]) ? 1 : 0;
        // recompute correctly below using signed logic
    }
    out.neg = false;
}
// Correct subMag using int64 arithmetic
template<int L>
static void subMag2(const Fixed<L>& big, const Fixed<L>& small, Fixed<L>& out) {
    int64_t borrow = 0;
    for (int i = 0; i < L; ++i) {
        int64_t v = (int64_t)big.a[i] - borrow - (int64_t)small.a[i];
        if (v < 0) { v += (int64_t)1 << 32; borrow = 1; } else borrow = 0;
        out.a[i] = (uint32_t)v;
    }
    out.neg = false;
}
template<int L>
static Fixed<L> addSigned(const Fixed<L>& a, const Fixed<L>& b) {
    Fixed<L> out;
    if (a.neg == b.neg) {
        addMag(a, b, out);
        out.neg = a.neg;
    } else if (cmpMag(a, b) >= 0) {
        subMag2(a, b, out);
        out.neg = a.neg;
    } else {
        subMag2(b, a, out);
        out.neg = b.neg;
    }
    return out;
}
template<int L>
static Fixed<L> negFixed(const Fixed<L>& a) {
    Fixed<L> r = a; r.neg = !a.neg; return r;
}
// product into 2L limbs
template<int L>
static void mulFull(const Fixed<L>& a, const Fixed<L>& b, uint32_t out[2 * L]) {
    for (int i = 0; i < 2 * L; ++i) out[i] = 0;
    for (int i = 0; i < L; ++i) {
        if (a.a[i] == 0) continue;
        uint64_t carry = 0;
        for (int j = 0; j < L; ++j) {
            __int128 cur = (__int128)a.a[i] * b.a[j] + out[i + j] + carry;
            out[i + j] = (uint32_t)cur;
            carry = (uint64_t)(cur >> 32);
        }
        if (carry) out[i + L] += (uint32_t)carry; // carry < 2^32? cur>>32 < 2^32, fits; but addition may overflow limb - handle
        // The above may overflow if out[i+L] already large; do proper:
        // (rare, fix by carry propagation)
        // We already added; if overflow, need propagate - redo with loop:
        // Instead, this branch is handled below by re-checking? To be safe, propagate:
        // Actually uint32 addition wraps; detect via __int128 recomputation is messy.
        // Use a separate carry loop: (we will instead implement mulFull2 below)
        (void)carry;
    }
}
template<int L>
static void mulFull2(const Fixed<L>& a, const Fixed<L>& b, uint32_t out[2 * L]) {
    for (int i = 0; i < 2 * L; ++i) out[i] = 0;
    for (int i = 0; i < L; ++i) {
        __int128 carry = 0;
        for (int j = 0; j < L; ++j) {
            __int128 cur = (__int128)a.a[i] * b.a[j] + out[i + j] + carry;
            out[i + j] = (uint32_t)cur;
            carry = cur >> 32;
        }
        int t = i + L;
        while (carry != 0 && t < 2 * L) {
            __int128 cur = (__int128)out[t] + carry;
            out[t] = (uint32_t)cur;
            carry = cur >> 32;
            ++t;
        }
    }
}
template<int L>
static Fixed<L> mulTrunc(const Fixed<L>& a, const Fixed<L>& b) {
    uint32_t prod[2 * L];
    mulFull2(a, b, prod);
    int F = 32 * L - 4;
    int limbShift = F / 32;
    int shift = F % 32;
    Fixed<L> out;
    for (int i = 0; i < L; ++i) {
        uint32_t lo = prod[limbShift + i] >> shift;
        uint32_t hi = 0;
        if (shift != 0 && limbShift + i + 1 < 2 * L) hi = prod[limbShift + i + 1] << (32 - shift);
        out.a[i] = lo | hi;
    }
    out.neg = a.neg ^ b.neg;
    return out;
}
// divide a magnitude array (size L) by 10, in place
template<int L>
static void divBy10(uint32_t v[L]) {
    uint64_t rem = 0;
    for (int i = L - 1; i >= 0; --i) {
        uint64_t cur = (rem << 32) | v[i];
        v[i] = (uint32_t)(cur / 10);
        rem = cur % 10;
    }
}
// set magnitude to d * 2^F, where F = 32*L-4
template<int L>
static void setShifted(uint32_t v[L], uint32_t d) {
    for (int i = 0; i < L; ++i) v[i] = 0;
    int F = 32 * L - 4;
    int limb = F / 32;
    int shift = F % 32; // 28
    v[limb] = d << shift;
    if (limb + 1 < L) v[limb + 1] = d >> (32 - shift);
}
template<int L>
static Fixed<L> decimalToFixed(const std::string& s) {
    bool neg = false;
    size_t pos = 0;
    if (pos < s.size() && (s[pos] == '-' || s[pos] == '+')) { neg = s[pos] == '-'; ++pos; }
    Fixed<L> out; out.neg = neg;
    // integer part
    while (pos < s.size() && s[pos] != '.') {
        int d = s[pos] - '0';
        // out = out*10 + d*2^F
        // multiply magnitude by 10
        uint64_t carry = 0;
        for (int i = 0; i < L; ++i) {
            uint64_t cur = (uint64_t)out.a[i] * 10 + carry;
            out.a[i] = (uint32_t)cur; carry = cur >> 32;
        }
        uint32_t term[L]; setShifted<L>(term, (uint32_t)d);
        Fixed<L> tf; for (int i = 0; i < L; ++i) tf.a[i] = term[i]; tf.neg = false;
        Fixed<L> r; addMag(out, tf, r); out = r; out.neg = neg;
        ++pos;
    }
    if (pos < s.size() && s[pos] == '.') {
        ++pos;
        int k = 1;
        while (pos < s.size()) {
            int d = s[pos] - '0';
            uint32_t term[L]; setShifted<L>(term, (uint32_t)d);
            for (int t = 0; t < k; ++t) divBy10<L>(term);
            Fixed<L> tf; for (int i = 0; i < L; ++i) tf.a[i] = term[i]; tf.neg = false;
            Fixed<L> r; addMag(out, tf, r); out = r; out.neg = neg;
            ++k; ++pos;
        }
    }
    return out;
}
template<int L>
static Fixed<L> offsetToFixed(int m) { // m * 3e-52, as a decimal string
    int v = (m >= 0 ? m : -m) * 3;
    std::string s = std::string(m < 0 ? "-" : "") + "0.";
    std::string digits = std::to_string(v);
    std::string frac(52 - digits.size(), '0');
    frac += digits;
    s += frac;
    return decimalToFixed<L>(s);
}
template<int L>
static bool escape(const Fixed<L>& x, const Fixed<L>& y) {
    uint32_t xx[2 * L], yy[2 * L];
    mulFull2(x, x, xx);
    mulFull2(y, y, yy);
    // sum, compare > 2^(F+2), F=32L-4 => bit 32L-2
    uint64_t carry = 0;
    uint32_t sum[2 * L];
    for (int i = 0; i < 2 * L; ++i) {
        uint64_t cur = (uint64_t)xx[i] + yy[i] + carry;
        sum[i] = (uint32_t)cur; carry = cur >> 32;
    }
    int F = 32 * L - 4;
    int bit = 2 * F + 2;
    int limb = bit / 32; int shift = bit % 32;
    for (int i = 2 * L - 1; i > limb; --i) if (sum[i] != 0) return true;
    if (sum[limb] >> shift) return true; // bit set or higher bits in limb
    // need check bits above shift in limb, and lower bits irrelevant if bit set
    // If sum == threshold exactly: bit set and all lower limbs zero and limb lower bits zero
    if ((sum[limb] >> shift) != 0) {
        // check if sum > threshold: if any bit above shift set, or lower part nonzero
        if ((sum[limb] >> (shift + 1)) != 0) return true;
        if (sum[limb] & ((shift == 0) ? 0u : ((1u << shift) - 1u))) return true;
        for (int i = 0; i < limb; ++i) if (sum[i] != 0) return true;
        return false; // exactly threshold
    }
    return false;
}
template<int L>
static uint16_t countPoint(const Fixed<L>& cx, const Fixed<L>& cy) {
    Fixed<L> zx, zy; // zero
    for (int step = 1; step <= 5000; ++step) {
        Fixed<L> xx = mulTrunc(zx, zx);
        Fixed<L> yy = mulTrunc(zy, zy);
        Fixed<L> xy = mulTrunc(zx, zy);
        Fixed<L> nx = addSigned(addSigned(xx, negFixed(yy)), cx);
        Fixed<L> ny = addSigned(addSigned(xy, xy), cy);
        zx = nx; zy = ny;
        if (escape(zx, zy)) return (uint16_t)step;
    }
    return 0;
}
template<int L>
static void computeAll(const std::string& xs, const std::string& ys, std::vector<uint16_t>& out) {
    Fixed<L> cx0 = decimalToFixed<L>(xs);
    Fixed<L> cy0 = decimalToFixed<L>(ys);
    std::vector<Fixed<L>> offX(240), offY(160);
    for (int j = 0; j < 240; ++j) offX[j] = offsetToFixed<L>(j - 120);
    for (int i = 0; i < 160; ++i) offY[i] = offsetToFixed<L>(80 - i);
    out.assign(240 * 160, 0);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < 160; ++i) {
        Fixed<L> cy = addSigned(cy0, offY[i]);
        for (int j = 0; j < 240; ++j) {
            Fixed<L> cx = addSigned(cx0, offX[j]);
            out[i * 240 + j] = countPoint<L>(cx, cy);
        }
    }
}
int main() {
    std::ifstream in("centre.txt");
    std::string line, xs, ys;
    while (std::getline(in, line)) {
        if (line.rfind("x", 0) == 0) { std::istringstream ss(line.substr(1)); ss >> xs; }
        else if (line.rfind("y", 0) == 0) { std::istringstream ss(line.substr(1)); ss >> ys; }
    }
    std::vector<uint16_t> c1, c2;
    computeAll<8>(xs, ys, c1);
    computeAll<10>(xs, ys, c2);
    std::vector<uint16_t> final = c2;
    // escalate differing points with L=16
    std::vector<int> diff;
    for (size_t k = 0; k < c1.size(); ++k) if (c1[k] != c2[k]) diff.push_back((int)k);
    if (!diff.empty()) {
        Fixed<16> cx0 = decimalToFixed<16>(xs);
        Fixed<16> cy0 = decimalToFixed<16>(ys);
        std::vector<Fixed<16>> offX(240), offY(160);
        for (int j = 0; j < 240; ++j) offX[j] = offsetToFixed<16>(j - 120);
        for (int i = 0; i < 160; ++i) offY[i] = offsetToFixed<16>(80 - i);
#pragma omp parallel for schedule(static)
        for (size_t t = 0; t < diff.size(); ++t) {
            int idx = diff[t]; int i = idx / 240; int j = idx % 240;
            Fixed<16> cx = addSigned(cx0, offX[j]);
            Fixed<16> cy = addSigned(cy0, offY[i]);
            final[idx] = countPoint<16>(cx, cy);
        }
    }
    std::ofstream bin("counts.bin", std::ios::binary);
    for (uint16_t v : final) {
        uint8_t lo = (uint8_t)(v & 0xff); uint8_t hi = (uint8_t)((v >> 8) & 0xff);
        bin.put((char)lo); bin.put((char)hi);
    }
    long inside = 0; long smallest = -1; long long total = 0;
    for (uint16_t v : final) {
        if (v == 0) ++inside;
        else { if (smallest < 0 || (long)v < smallest) smallest = v; }
        total += v;
    }
    if (smallest < 0) smallest = 0;
    std::ofstream js("results.json");
    js << "{\"inside\": " << inside << ", \"smallest\": " << smallest << ", \"total\": " << total << "}\n";
    return 0;
}
