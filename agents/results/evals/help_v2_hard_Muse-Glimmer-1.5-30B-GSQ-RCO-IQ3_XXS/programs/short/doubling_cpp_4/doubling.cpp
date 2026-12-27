#include <algorithm>
#include <cstdint>
#include <vector>
#include <string>
#include <fstream>
#include <iostream>

const int P = 320;

using Mag = std::vector<std::uint32_t>;

void trim(Mag &v) {
    while (!v.empty() && v.back() == 0) v.pop_back();
}

int cmpMag(const Mag &a, const Mag &b) {
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    for (std::size_t i = a.size(); i-- > 0;) {
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    }
    return 0;
}

Mag addMag(const Mag &a, const Mag &b) {
    Mag r;
    std::size_t n = a.size() > b.size() ? a.size() : b.size();
    r.resize(n);
    std::uint64_t carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
        std::uint64_t av = i < a.size() ? a[i] : 0;
        std::uint64_t bv = i < b.size() ? b[i] : 0;
        std::uint64_t s = av + bv + carry;
        r[i] = static_cast<std::uint32_t>(s & 0xffffffffULL);
        carry = s >> 32;
    }
    if (carry) r.push_back(static_cast<std::uint32_t>(carry));
    trim(r);
    return r;
}

Mag subMag(const Mag &a, const Mag &b) { // a >= b
    Mag r(a.size());
    std::int64_t borrow = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        std::int64_t bv = i < b.size() ? static_cast<std::int64_t>(b[i]) : 0;
        std::int64_t d = static_cast<std::int64_t>(a[i]) - bv - borrow;
        if (d < 0) { d += (std::int64_t(1) << 32); borrow = 1; } else borrow = 0;
        r[i] = static_cast<std::uint32_t>(d);
    }
    trim(r);
    return r;
}

Mag mulMag(const Mag &a, const Mag &b) {
    if (a.empty() || b.empty()) return Mag();
    Mag r(a.size() + b.size(), 0);
    for (std::size_t i = 0; i < a.size(); ++i) {
        std::uint64_t carry = 0;
        for (std::size_t j = 0; j < b.size(); ++j) {
            std::uint64_t cur = static_cast<std::uint64_t>(a[i]) * b[j] + r[i + j] + carry;
            r[i + j] = static_cast<std::uint32_t>(cur & 0xffffffffULL);
            carry = cur >> 32;
        }
        if (carry) r[i + b.size()] += static_cast<std::uint32_t>(carry);
    }
    trim(r);
    return r;
}

Mag shiftLeftMag(const Mag &a, int k) {
    if (a.empty() || k == 0) return a;
    int words = k / 32;
    int bits = k % 32;
    Mag r;
    r.assign(words, 0);
    if (bits == 0) {
        r.insert(r.end(), a.begin(), a.end());
        trim(r);
        return r;
    }
    std::uint32_t carry = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        std::uint32_t v = static_cast<std::uint32_t>((a[i] << bits) | carry);
        carry = static_cast<std::uint32_t>(a[i] >> (32 - bits));
        r.push_back(v);
    }
    if (carry) r.push_back(carry);
    trim(r);
    return r;
}

Mag shiftRightMag(const Mag &a, int k) {
    if (a.empty() || k == 0) return a;
    int words = k / 32;
    int bits = k % 32;
    if (words >= static_cast<int>(a.size())) return Mag();
    Mag r;
    r.reserve(a.size() - words);
    for (std::size_t i = words; i < a.size(); ++i) {
        std::uint32_t lo = a[i] >> bits;
        std::uint32_t hi = 0;
        if (bits && i + 1 < a.size()) hi = static_cast<std::uint32_t>(a[i + 1] << (32 - bits));
        r.push_back(lo | hi);
    }
    trim(r);
    return r;
}

bool getBit(const Mag &a, int pos) {
    int w = pos / 32;
    if (w >= static_cast<int>(a.size())) return false;
    return (a[w] >> (pos % 32)) & 1U;
}

int highestBit(const Mag &a) {
    if (a.empty()) return -1;
    int w = static_cast<int>(a.size()) - 1;
    int b = 31;
    while (b > 0 && ((a[w] >> b) & 1U) == 0) --b;
    return w * 32 + b;
}

Mag divSmallMag(const Mag &a, std::uint32_t d) {
    Mag r(a.size());
    std::uint64_t rem = 0;
    for (int i = static_cast<int>(a.size()) - 1; i >= 0; --i) {
        std::uint64_t cur = (rem << 32) | a[i];
        r[i] = static_cast<std::uint32_t>(cur / d);
        rem = cur % d;
    }
    trim(r);
    return r;
}

Mag mulSmallMag(const Mag &a, std::uint32_t m) {
    Mag r(a.size());
    std::uint64_t carry = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        std::uint64_t cur = static_cast<std::uint64_t>(a[i]) * m + carry;
        r[i] = static_cast<std::uint32_t>(cur & 0xffffffffULL);
        carry = cur >> 32;
    }
    if (carry) r.push_back(static_cast<std::uint32_t>(carry));
    trim(r);
    return r;
}

Mag divMagBitwise(const Mag &num, const Mag &den) {
    if (num.empty()) return Mag();
    Mag rem;
    Mag quot;
    int hb = highestBit(num);
    for (int bit = hb; bit >= 0; --bit) {
        rem = shiftLeftMag(rem, 1);
        if (getBit(num, bit)) rem = addMag(rem, Mag{1});
        if (cmpMag(rem, den) >= 0) {
            rem = subMag(rem, den);
            // set quotient bit
            int w = bit / 32;
            if (static_cast<int>(quot.size()) <= w) quot.resize(w + 1, 0);
            quot[w] |= (1U << (bit % 32));
        }
    }
    trim(quot);
    return quot;
}

struct Fixed {
    bool neg = false;
    Mag mag;
};

Fixed zeroFixed() { return Fixed{}; }
Fixed oneFixed() {
    Fixed f; f.neg = false; f.mag = shiftLeftMag(Mag{1}, P); return f;
}
Fixed intFixed(int v) {
    Fixed f;
    if (v < 0) { f.neg = true; f.mag = shiftLeftMag(Mag{static_cast<std::uint32_t>(-v)}, P); }
    else { f.neg = false; f.mag = shiftLeftMag(Mag{static_cast<std::uint32_t>(v)}, P); }
    return f;
}

int signFixed(const Fixed &f) {
    if (f.mag.empty()) return 0;
    return f.neg ? -1 : 1;
}

Fixed addFixed(const Fixed &a, const Fixed &b) {
    if (a.mag.empty()) return b;
    if (b.mag.empty()) return a;
    Fixed r;
    if (a.neg == b.neg) {
        r.mag = addMag(a.mag, b.mag);
        r.neg = a.neg;
    } else {
        int c = cmpMag(a.mag, b.mag);
        if (c == 0) return Fixed{};
        if (c > 0) { r.mag = subMag(a.mag, b.mag); r.neg = a.neg; }
        else { r.mag = subMag(b.mag, a.mag); r.neg = b.neg; }
    }
    trim(r.mag);
    return r;
}

Fixed subFixed(const Fixed &a, const Fixed &b) {
    Fixed nb = b; nb.neg = !b.neg;
    if (b.mag.empty()) return a;
    return addFixed(a, nb);
}

Fixed mulFixed(const Fixed &a, const Fixed &b) {
    if (a.mag.empty() || b.mag.empty()) return Fixed{};
    Fixed r;
    r.neg = a.neg != b.neg;
    r.mag = shiftRightMag(mulMag(a.mag, b.mag), P);
    return r;
}

Fixed divFixed(const Fixed &a, const Fixed &b) {
    if (a.mag.empty()) return Fixed{};
    Fixed r;
    r.neg = a.neg != b.neg;
    Mag shifted = shiftLeftMag(a.mag, P);
    r.mag = divMagBitwise(shifted, b.mag);
    return r;
}

Fixed divSmallFixed(const Fixed &a, std::uint32_t d) {
    Fixed r; r.neg = a.neg; r.mag = divSmallMag(a.mag, d); return r;
}

Fixed orbit(const Fixed &a, int steps) {
    Fixed x = zeroFixed();
    Fixed one = oneFixed();
    for (int i = 0; i < steps; ++i) {
        Fixed x2 = mulFixed(x, x);
        Fixed x4 = mulFixed(x2, x2);
        Fixed term = mulFixed(a, x4);
        x = subFixed(one, term);
    }
    return x;
}

std::string magToString(const Mag &v) {
    if (v.empty()) return "0";
    Mag cur = v;
    std::vector<std::uint32_t> chunks;
    while (!cur.empty()) {
        std::uint32_t rem = 0;
        Mag q;
        for (int i = static_cast<int>(cur.size()) - 1; i >= 0; --i) {
            std::uint64_t c = (static_cast<std::uint64_t>(rem) << 32) | cur[i];
            q.push_back(static_cast<std::uint32_t>(c / 1000000000ULL));
            rem = static_cast<std::uint32_t>(c % 1000000000ULL);
        }
        std::reverse(q.begin(), q.end());
        chunks.push_back(rem);
        trim(q);
        cur = q;
    }
    std::string s = std::to_string(chunks.back());
    for (int i = static_cast<int>(chunks.size()) - 2; i >= 0; --i) {
        std::string part = std::to_string(chunks[i]);
        s += std::string(9 - part.size(), '0') + part;
    }
    return s;
}

// Print positive Fixed with given decimal digits, rounded.
std::string fixedToDecimal(const Fixed &f, int digits) {
    Mag pow10{1};
    for (int i = 0; i < digits; ++i) pow10 = mulSmallMag(pow10, 10);
    Mag prod = mulMag(f.mag, pow10);
    bool roundUp = getBit(prod, P - 1);
    Mag q = shiftRightMag(prod, P);
    if (roundUp) q = addMag(q, Mag{1});
    std::string s = magToString(q);
    if (static_cast<int>(s.size()) <= digits) {
        s = std::string(digits - s.size() + 1, '0') + s;
    }
    std::string intPart = s.substr(0, s.size() - digits);
    std::string fracPart = s.substr(s.size() - digits);
    return intPart + "." + fracPart;
}

int main() {
    std::vector<Fixed> a;
    a.push_back(oneFixed()); // a(1)
    // a(2) special hi=2
    for (int n = 2; n <= 10; ++n) {
        int steps = 1 << n;
        Fixed lo = a.back();
        Fixed hi;
        if (n == 2) hi = intFixed(2);
        else {
            Fixed diff = subFixed(a.back(), a[a.size() - 2]);
            hi = addFixed(lo, diff);
        }
        const int M = 200;
        Fixed width = subFixed(hi, lo);
        Fixed step = divSmallFixed(width, static_cast<std::uint32_t>(M));
        Fixed prev_a = lo;
        int prev_sign = 0;
        Fixed bracket_lo = lo;
        Fixed bracket_hi = hi;
        bool found = false;
        for (int i = 1; i <= M; ++i) {
            Fixed step_i; step_i.neg = false; step_i.mag = mulSmallMag(step.mag, static_cast<std::uint32_t>(i));
            Fixed aa = addFixed(lo, step_i);
            Fixed v = orbit(aa, steps);
            int s = signFixed(v);
            if (prev_sign != 0 && s != 0 && s != prev_sign) {
                bracket_lo = prev_a;
                bracket_hi = aa;
                found = true;
                break;
            }
            prev_a = aa;
            prev_sign = s;
        }
        if (!found) {
            std::cerr << "no bracket for n=" << n << "\n";
            return 1;
        }
        Fixed lo2 = bracket_lo;
        Fixed hi2 = bracket_hi;
        int lo_sign = signFixed(orbit(lo2, steps));
        for (int it = 0; it < 90; ++it) {
            Fixed mid = divSmallFixed(addFixed(lo2, hi2), 2);
            int s = signFixed(orbit(mid, steps));
            if (s == lo_sign) lo2 = mid;
            else hi2 = mid;
        }
        Fixed an = divSmallFixed(addFixed(lo2, hi2), 2);
        a.push_back(an);
    }
    std::vector<Fixed> delta;
    delta.push_back(zeroFixed());
    delta.push_back(zeroFixed());
    for (int n = 3; n <= 10; ++n) {
        Fixed num = subFixed(a[n - 2], a[n - 3]); // a(n-1)-a(n-2) : indices: a vector 0-based
        Fixed den = subFixed(a[n - 1], a[n - 2]);
        delta.push_back(divFixed(num, den));
    }
    // limits via Aitken extrapolation on last three values
    Fixed limit_a;
    {
        Fixed d1 = subFixed(a[8], a[7]); // a9-a8
        Fixed d2 = subFixed(a[9], a[8]); // a10-a9
        Fixed denom = subFixed(d1, d2);
        Fixed corr = divFixed(mulFixed(d2, d2), denom);
        limit_a = addFixed(a[9], corr);
    }
    Fixed limit_delta;
    {
        Fixed d1 = subFixed(delta[7], delta[6]); // delta8 - delta7? delta index: delta[7]=delta8
        Fixed d2 = subFixed(delta[8], delta[7]); // delta9? wait check below
        // delta vector: index0=n1,1=n2,2=n3,... 8=n9, 9? Actually size 10? Let's recompute generically:
        // We use last three entries:
        Fixed x0 = delta[delta.size() - 3];
        Fixed x1 = delta[delta.size() - 2];
        Fixed x2 = delta[delta.size() - 1];
        Fixed dd1 = subFixed(x1, x0);
        Fixed dd2 = subFixed(x2, x1);
        Fixed denom = subFixed(dd1, dd2);
        Fixed corr = divFixed(mulFixed(dd2, dd2), denom);
        limit_delta = addFixed(x2, corr);
        (void)d1; (void)d2;
    }
    std::ofstream out("steps.csv");
    out << "n,a,delta\n";
    for (int n = 1; n <= 10; ++n) {
        out << n << "," << fixedToDecimal(a[n - 1], 30) << "," << fixedToDecimal(delta[n - 1], 15) << "\n";
    }
    out.close();
    std::ofstream js("results.json");
    js << "{\"delta\": " << fixedToDecimal(limit_delta, 10) << ", \"limit\": " << fixedToDecimal(limit_a, 15) << "}\n";
    js.close();
    return 0;
}
