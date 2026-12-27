#include <cstdint>
#include <string>
#include <vector>
#include <fstream>
#include <iostream>

const int L = 21;
const int SHIFT = 20; // 180 decimal digits
const uint32_t BASE = 1000000000u;

struct Big {
    bool neg = false;
    uint32_t d[L] = {};
};

bool isZeroMag(const Big &b) {
    for (int i = 0; i < L; ++i) if (b.d[i] != 0) return false;
    return true;
}
bool isZero(const Big &b) { return isZeroMag(b); }

int cmpMag(const Big &a, const Big &b) {
    for (int i = L - 1; i >= 0; --i) {
        if (a.d[i] != b.d[i]) return a.d[i] > b.d[i] ? 1 : -1;
    }
    return 0;
}
int cmp(const Big &a, const Big &b) {
    if (a.neg != b.neg) return a.neg ? -1 : 1;
    int c = cmpMag(a, b);
    return a.neg ? -c : c;
}

Big addMag(const Big &a, const Big &b) {
    Big r;
    uint64_t carry = 0;
    for (int i = 0; i < L; ++i) {
        uint64_t s = (uint64_t)a.d[i] + b.d[i] + carry;
        r.d[i] = (uint32_t)(s % BASE);
        carry = s / BASE;
    }
    return r;
}
Big subMag(const Big &a, const Big &b) {
    Big r;
    int64_t borrow = 0;
    for (int i = 0; i < L; ++i) {
        int64_t v = (int64_t)a.d[i] - (int64_t)b.d[i] - borrow;
        if (v < 0) { v += BASE; borrow = 1; } else borrow = 0;
        r.d[i] = (uint32_t)v;
    }
    return r;
}
Big add(const Big &a, const Big &b) {
    if (a.neg == b.neg) {
        Big r = addMag(a, b);
        r.neg = a.neg && !isZeroMag(r);
        return r;
    }
    int c = cmpMag(a, b);
    if (c == 0) return Big();
    if (c > 0) { Big r = subMag(a, b); r.neg = a.neg && !isZeroMag(r); return r; }
    Big r = subMag(b, a); r.neg = b.neg && !isZeroMag(r); return r;
}
Big negated(const Big &a) { Big r = a; if (!isZeroMag(r)) r.neg = !r.neg; return r; }
Big sub(const Big &a, const Big &b) { return add(a, negated(b)); }

Big mul(const Big &a, const Big &b) {
    if (isZeroMag(a) || isZeroMag(b)) return Big();
    __int128 acc[2 * L] = {};
    for (int i = 0; i < L; ++i) if (a.d[i])
        for (int j = 0; j < L; ++j) if (b.d[j])
            acc[i + j] += (__int128)a.d[i] * (__int128)b.d[j];
    uint32_t tmp[2 * L];
    __int128 carry = 0;
    for (int i = 0; i < 2 * L; ++i) {
        __int128 v = acc[i] + carry;
        tmp[i] = (uint32_t)(v % BASE);
        carry = v / BASE;
    }
    Big r;
    r.neg = a.neg != b.neg;
    for (int i = 0; i < L; ++i) r.d[i] = tmp[i + SHIFT];
    if (isZeroMag(r)) r.neg = false;
    return r;
}

Big divSmall(const Big &a, uint32_t div) {
    Big r; r.neg = a.neg;
    uint64_t rem = 0;
    for (int i = L - 1; i >= 0; --i) {
        uint64_t cur = rem * BASE + a.d[i];
        r.d[i] = (uint32_t)(cur / div);
        rem = cur % div;
    }
    if (isZeroMag(r)) r.neg = false;
    return r;
}

Big makePow10Neg(int k) {
    Big r;
    int e = SHIFT * 9 - k;
    int limb = e / 9;
    int rem = e % 9;
    uint32_t digit = 1;
    for (int i = 0; i < rem; ++i) digit *= 10u;
    r.d[limb] = digit;
    return r;
}
Big makeOne() { return makePow10Neg(0); }

std::vector<uint32_t> toVec(const Big &b) {
    std::vector<uint32_t> v;
    for (int i = 0; i < L; ++i) v.push_back(b.d[i]);
    while (v.size() > 1 && v.back() == 0) v.pop_back();
    return v;
}
int cmpVec(const std::vector<uint32_t> &a, const std::vector<uint32_t> &b) {
    if (a.size() != b.size()) return a.size() > b.size() ? 1 : -1;
    for (int i = (int)a.size() - 1; i >= 0; --i)
        if (a[i] != b[i]) return a[i] > b[i] ? 1 : -1;
    return 0;
}
std::vector<uint32_t> subVec(const std::vector<uint32_t> &a, const std::vector<uint32_t> &b) {
    std::vector<uint32_t> r = a;
    int64_t borrow = 0;
    for (size_t i = 0; i < r.size(); ++i) {
        int64_t bv = i < b.size() ? (int64_t)b[i] : 0;
        int64_t v = (int64_t)r[i] - bv - borrow;
        if (v < 0) { v += BASE; borrow = 1; } else borrow = 0;
        r[i] = (uint32_t)v;
    }
    while (r.size() > 1 && r.back() == 0) r.pop_back();
    return r;
}
std::vector<uint32_t> mulSmallVec(const std::vector<uint32_t> &a, uint32_t m) {
    if (m == 0) return std::vector<uint32_t>{0};
    std::vector<uint32_t> r(a.size());
    uint64_t carry = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint64_t v = (uint64_t)a[i] * m + carry;
        r[i] = (uint32_t)(v % BASE);
        carry = v / BASE;
    }
    if (carry) r.push_back((uint32_t)carry);
    while (r.size() > 1 && r.back() == 0) r.pop_back();
    return r;
}

Big divMagBig(const Big &num, const Big &den) {
    std::vector<uint32_t> divisor = toVec(den);
    std::vector<uint32_t> numerator = toVec(num);
    std::vector<uint32_t> shifted(SHIFT, 0);
    shifted.insert(shifted.end(), numerator.begin(), numerator.end());
    std::vector<uint32_t> q(shifted.size(), 0);
    std::vector<uint32_t> rem{0};
    for (int idx = (int)shifted.size() - 1; idx >= 0; --idx) {
        uint64_t carry = shifted[idx];
        for (size_t i = 0; i < rem.size(); ++i) {
            uint64_t v = (uint64_t)rem[i] * BASE + carry;
            rem[i] = (uint32_t)(v % BASE);
            carry = v / BASE;
        }
        if (carry) rem.push_back((uint32_t)carry);
        while (rem.size() > 1 && rem.back() == 0) rem.pop_back();
        uint32_t lo = 0, hi = BASE - 1;
        uint32_t best = 0;
        while (lo <= hi) {
            uint32_t mid = lo + (hi - lo) / 2;
            std::vector<uint32_t> prod = mulSmallVec(divisor, mid);
            if (cmpVec(prod, rem) <= 0) {
                best = mid;
                if (mid == BASE - 1) break;
                lo = mid + 1;
            } else {
                if (mid == 0) break;
                hi = mid - 1;
            }
        }
        q[idx] = best;
        if (best != 0) rem = subVec(rem, mulSmallVec(divisor, best));
    }
    Big r;
    for (int i = 0; i < L; ++i) r.d[i] = i < (int)q.size() ? q[i] : 0;
    return r;
}
Big divide(const Big &a, const Big &b) {
    if (isZeroMag(a)) return Big();
    Big r = divMagBig(a, b);
    r.neg = a.neg != b.neg;
    if (isZeroMag(r)) r.neg = false;
    return r;
}

std::string printBig(const Big &b, int decimals) {
    // Build exactly L*9 digit string; value = int / 10^180.
    std::string full;
    for (int i = L - 1; i >= 0; --i) {
        std::string limb = std::to_string(b.d[i]);
        full += std::string(9 - limb.size(), '0') + limb;
    }
    int fracDigits = SHIFT * 9; // 180
    int intDigits = (int)full.size() - fracDigits; // 9
    std::string intPart = full.substr(0, intDigits);
    std::string fracPart = full.substr(intDigits, fracDigits);
    // round to decimals
    std::string rounded = fracPart.substr(0, decimals);
    if (decimals < fracDigits && fracPart[decimals] >= '5') {
        // increment rounded (and possibly intPart)
        int carry = 1;
        for (int i = decimals - 1; i >= 0 && carry; --i) {
            int v = (rounded[i] - '0') + carry;
            rounded[i] = (char)('0' + (v % 10));
            carry = v / 10;
        }
        if (carry) {
            for (int i = (int)intPart.size() - 1; i >= 0 && carry; --i) {
                int v = (intPart[i] - '0') + carry;
                intPart[i] = (char)('0' + (v % 10));
                carry = v / 10;
            }
            if (carry) intPart = "1" + intPart;
        }
    }
    // trim leading zeros of intPart
    size_t first = intPart.find_first_not_of('0');
    if (first == std::string::npos) intPart = "0";
    else intPart = intPart.substr(first);
    std::string out;
    if (b.neg && !isZeroMag(b)) out += '-';
    out += intPart;
    if (decimals > 0) { out += '.'; out += rounded; }
    return out;
}

Big orbitX(const Big &a, int steps) {
    Big x; // 0
    Big one = makeOne();
    for (int i = 0; i < steps; ++i) {
        Big x2 = mul(x, x);
        Big x4 = mul(x2, x2);
        Big term = mul(a, x4);
        x = sub(one, term);
    }
    return x;
}

int signOf(const Big &b) {
    if (isZeroMag(b)) return 0;
    return b.neg ? -1 : 1;
}

int main() {
    std::vector<Big> avals;
    avals.push_back(makeOne()); // a(1)
    Big threshold = makePow10Neg(35);
    // a(2)
    {
        Big prev = avals[0];
        Big step = makePow10Neg(2); // 0.01
        int M = 4;
        Big cur = add(prev, step);
        Big fprev = orbitX(cur, M);
        Big lo, hi, flo;
        while (true) {
            Big nxt = add(cur, step);
            Big f = orbitX(nxt, M);
            if (signOf(f) != signOf(fprev)) { lo = cur; hi = nxt; flo = fprev; break; }
            cur = nxt; fprev = f;
        }
        while (cmp(sub(hi, lo), threshold) > 0) {
            Big mid = divSmall(add(lo, hi), 2);
            Big fm = orbitX(mid, M);
            if (signOf(fm) == 0) { lo = mid; hi = mid; break; }
            if (signOf(fm) == signOf(flo)) { lo = mid; flo = fm; }
            else hi = mid;
        }
        avals.push_back(divSmall(add(lo, hi), 2));
    }
    for (int n = 3; n <= 10; ++n) {
        Big prev = avals[n - 2];
        Big prev2 = avals[n - 3];
        Big step = divSmall(sub(prev, prev2), 20);
        int M = 1 << n;
        Big cur = add(prev, step);
        Big fprev = orbitX(cur, M);
        Big lo, hi, flo;
        while (true) {
            Big nxt = add(cur, step);
            Big f = orbitX(nxt, M);
            if (signOf(f) != signOf(fprev)) { lo = cur; hi = nxt; flo = fprev; break; }
            cur = nxt; fprev = f;
        }
        while (cmp(sub(hi, lo), threshold) > 0) {
            Big mid = divSmall(add(lo, hi), 2);
            Big fm = orbitX(mid, M);
            if (signOf(fm) == 0) { lo = mid; hi = mid; break; }
            if (signOf(fm) == signOf(flo)) { lo = mid; flo = fm; }
            else hi = mid;
        }
        avals.push_back(divSmall(add(lo, hi), 2));
    }
    std::vector<Big> deltas(11);
    for (int n = 3; n <= 10; ++n) {
        deltas[n] = divide(sub(avals[n - 2], avals[n - 3]), sub(avals[n - 1], avals[n - 2]));
    }
    // extrapolate delta limit using last two differences
    Big diff10 = sub(deltas[10], deltas[9]);
    Big diff9 = sub(deltas[9], deltas[8]);
    Big r = divide(diff10, diff9);
    // L = delta10 + diff10 * r / (1 - r)
    Big oneMinusR = sub(makeOne(), r);
    Big correction = divide(mul(diff10, r), oneMinusR);
    Big deltaLimit = add(deltas[10], correction);
    // limit of a: a10 + (a10-a9)/(deltaLimit-1)
    Big tail = divide(sub(avals[9], avals[8]), sub(deltaLimit, makeOne()));
    Big limitA = add(avals[9], tail);

    std::ofstream out("steps.csv");
    out << "n,a,delta\n";
    for (int n = 1; n <= 10; ++n) {
        out << n << ',' << printBig(avals[n - 1], 30) << ',';
        if (n <= 2) out << "0\n";
        else out << printBig(deltas[n], 15) << "\n";
    }
    std::ofstream res("results.json");
    res << "{\"delta\": " << printBig(deltaLimit, 15)
        << ", \"limit\": " << printBig(limitA, 20) << "}\n";
    return 0;
}
