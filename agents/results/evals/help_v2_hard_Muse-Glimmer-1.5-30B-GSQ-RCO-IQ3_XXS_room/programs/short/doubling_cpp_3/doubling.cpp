#include <cstdint>
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>

constexpr int B = 256;

// Unsigned big integer, little-endian base 2^32.
struct Big {
    std::vector<std::uint32_t> w;
    void trim() {
        while (!w.empty() && w.back() == 0) w.pop_back();
    }
    bool isZero() const { return w.empty(); }
    int bitLen() const {
        if (w.empty()) return 0;
        int len = (int)(w.size() - 1) * 32;
        std::uint32_t top = w.back();
        while (top) { ++len; top >>= 1; }
        return len;
    }
    bool getBit(int i) const {
        int idx = i / 32;
        if (idx >= (int)w.size()) return false;
        return (w[idx] >> (i % 32)) & 1u;
    }
    void setBit(int i) {
        int idx = i / 32;
        if (idx >= (int)w.size()) w.resize(idx + 1, 0);
        w[idx] |= (1u << (i % 32));
    }
};

static int cmpBig(const Big& a, const Big& b) {
    if (a.w.size() != b.w.size()) return a.w.size() < b.w.size() ? -1 : 1;
    for (int i = (int)a.w.size() - 1; i >= 0; --i) {
        if (a.w[i] != b.w[i]) return a.w[i] < b.w[i] ? -1 : 1;
    }
    return 0;
}

static Big addBig(const Big& a, const Big& b) {
    Big r;
    std::size_t n = std::max(a.w.size(), b.w.size());
    r.w.resize(n + 1, 0);
    std::uint64_t carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
        std::uint64_t av = i < a.w.size() ? a.w[i] : 0;
        std::uint64_t bv = i < b.w.size() ? b.w[i] : 0;
        std::uint64_t s = av + bv + carry;
        r.w[i] = (std::uint32_t)(s & 0xffffffffULL);
        carry = s >> 32;
    }
    r.w[n] = (std::uint32_t)carry;
    r.trim();
    return r;
}

// Requires a >= b.
static Big subBig(const Big& a, const Big& b) {
    Big r;
    r.w.resize(a.w.size(), 0);
    std::int64_t borrow = 0;
    for (std::size_t i = 0; i < a.w.size(); ++i) {
        std::int64_t av = (std::int64_t)a.w[i];
        std::int64_t bv = i < b.w.size() ? (std::int64_t)b.w[i] : 0;
        std::int64_t d = av - bv - borrow;
        if (d < 0) { d += (std::int64_t)1 << 32; borrow = 1; } else borrow = 0;
        r.w[i] = (std::uint32_t)d;
    }
    r.trim();
    return r;
}

static Big mulBig(const Big& a, const Big& b) {
    if (a.isZero() || b.isZero()) return Big();
    Big r;
    r.w.assign(a.w.size() + b.w.size(), 0);
    for (std::size_t i = 0; i < a.w.size(); ++i) {
        std::uint64_t carry = 0;
        for (std::size_t j = 0; j < b.w.size(); ++j) {
            std::uint64_t cur = (std::uint64_t)a.w[i] * b.w[j] + r.w[i + j] + carry;
            r.w[i + j] = (std::uint32_t)(cur & 0xffffffffULL);
            carry = cur >> 32;
        }
        r.w[i + b.w.size()] = (std::uint32_t)carry;
    }
    r.trim();
    return r;
}

static Big shiftLeft(const Big& a, int k) {
    if (a.isZero() || k == 0) return a;
    int words = k / 32;
    int bits = k % 32;
    Big r;
    r.w.assign(words + a.w.size() + 1, 0);
    for (std::size_t i = 0; i < a.w.size(); ++i) {
        r.w[words + i] |= (std::uint32_t)((std::uint64_t)a.w[i] << bits);
        if (bits) r.w[words + i + 1] |= (std::uint32_t)(a.w[i] >> (32 - bits));
    }
    r.trim();
    return r;
}

static Big shiftRight(const Big& a, int k) {
    if (a.isZero()) return Big();
    int words = k / 32;
    int bits = k % 32;
    if (words >= (int)a.w.size()) return Big();
    Big r;
    r.w.resize(a.w.size() - words);
    for (std::size_t i = 0; i < r.w.size(); ++i) {
        std::uint64_t v = (std::uint64_t)a.w[i + words] >> bits;
        if (bits && i + words + 1 < a.w.size()) v |= (std::uint64_t)a.w[i + words + 1] << (32 - bits);
        r.w[i] = (std::uint32_t)v;
    }
    r.trim();
    return r;
}

static Big mulSmall(const Big& a, std::uint32_t m) {
    if (a.isZero() || m == 0) return Big();
    Big r;
    r.w.resize(a.w.size() + 1, 0);
    std::uint64_t carry = 0;
    for (std::size_t i = 0; i < a.w.size(); ++i) {
        std::uint64_t cur = (std::uint64_t)a.w[i] * m + carry;
        r.w[i] = (std::uint32_t)(cur & 0xffffffffULL);
        carry = cur >> 32;
    }
    r.w[a.w.size()] = (std::uint32_t)carry;
    r.trim();
    return r;
}

// Divide a by d (d != 0). Returns quotient; remainder in rem.
static Big divmodBig(const Big& a, const Big& d, Big& rem) {
    if (cmpBig(a, d) < 0) { rem = a; return Big(); }
    int n = a.bitLen();
    Big q;
    rem = Big();
    for (int i = n - 1; i >= 0; --i) {
        // rem = rem*2 + bit i of a
        Big nr;
        nr.w.assign(rem.w.size() + 1, 0);
        std::uint32_t carry = a.getBit(i) ? 1u : 0u;
        for (std::size_t j = 0; j < rem.w.size(); ++j) {
            std::uint32_t nv = (rem.w[j] << 1) | carry;
            carry = rem.w[j] >> 31;
            nr.w[j] = nv;
        }
        nr.w[rem.w.size()] = carry;
        nr.trim();
        rem = nr;
        if (cmpBig(rem, d) >= 0) {
            rem = subBig(rem, d);
            q.setBit(i);
        }
    }
    q.trim();
    return q;
}

struct Fixed {
    int sign = 0; // -1, 0, 1
    Big mag;      // scaled by 2^B
    bool isZero() const { return sign == 0; }
};

static Fixed makeFixed(int s, Big m) {
    m.trim();
    if (m.isZero()) return Fixed();
    Fixed f;
    f.sign = s;
    f.mag = m;
    return f;
}

static Fixed fixedFromInt(long long v) {
    if (v == 0) return Fixed();
    Big m;
    std::uint64_t uv = v < 0 ? (std::uint64_t)(-v) : (std::uint64_t)v;
    m.w.push_back((std::uint32_t)(uv & 0xffffffffULL));
    if (uv >> 32) m.w.push_back((std::uint32_t)(uv >> 32));
    m = shiftLeft(m, B);
    return makeFixed(v < 0 ? -1 : 1, m);
}

static Fixed fixedFromDecimal(const std::string& s) {
    // Parse sign, integer and fraction digits; value = digits / 10^k.
    int sign = 1;
    std::size_t i = 0;
    if (i < s.size() && s[i] == '-') { sign = -1; ++i; }
    std::string digits;
    int fracDigits = 0;
    bool inFrac = false;
    for (; i < s.size(); ++i) {
        if (s[i] == '.') { inFrac = true; continue; }
        if (s[i] < '0' || s[i] > '9') continue;
        digits.push_back(s[i]);
        if (inFrac) ++fracDigits;
    }
    Big num;
    for (char c : digits) {
        num = mulSmall(num, 10);
        if (c != '0') {
            Big d; d.w.push_back((std::uint32_t)(c - '0'));
            num = addBig(num, d);
        }
    }
    Big denom;
    denom.w.push_back(1);
    for (int j = 0; j < fracDigits; ++j) denom = mulSmall(denom, 10);
    Big rem;
    Big scaled = divmodBig(shiftLeft(num, B), denom, rem);
    return makeFixed(sign, scaled);
}

static Fixed addFixed(const Fixed& a, const Fixed& b) {
    if (a.isZero()) return b;
    if (b.isZero()) return a;
    if (a.sign == b.sign) return makeFixed(a.sign, addBig(a.mag, b.mag));
    int c = cmpBig(a.mag, b.mag);
    if (c == 0) return Fixed();
    if (c > 0) return makeFixed(a.sign, subBig(a.mag, b.mag));
    return makeFixed(b.sign, subBig(b.mag, a.mag));
}

static Fixed subFixed(const Fixed& a, const Fixed& b) {
    Fixed nb = b;
    if (!nb.isZero()) nb.sign = -nb.sign;
    return addFixed(a, nb);
}

static Fixed mulFixed(const Fixed& a, const Fixed& b) {
    if (a.isZero() || b.isZero()) return Fixed();
    Big m = shiftRight(mulBig(a.mag, b.mag), B);
    return makeFixed(a.sign * b.sign, m);
}

static Fixed divFixed(const Fixed& a, const Fixed& b) {
    if (a.isZero()) return Fixed();
    Big rem;
    Big q = divmodBig(shiftLeft(a.mag, B), b.mag, rem);
    return makeFixed(a.sign * b.sign, q);
}

static std::string bigToDecimalString(const Big& a) {
    if (a.isZero()) return "0";
    Big cur = a;
    std::vector<std::uint32_t> chunks;
    while (!cur.isZero()) {
        Big rem;
        // divide by 10^9 via divmod with small divisor using generic divmod
        Big d; d.w.push_back(1000000000u);
        Big q = divmodBig(cur, d, rem);
        chunks.push_back(rem.isZero() ? 0u : rem.w[0]);
        cur = q;
    }
    std::string out = std::to_string(chunks.back());
    for (int i = (int)chunks.size() - 2; i >= 0; --i) {
        std::string part = std::to_string(chunks[i]);
        out += std::string(9 - part.size(), '0') + part;
    }
    return out;
}

static std::string fixedToDecimal(const Fixed& f, int places) {
    if (f.isZero()) return std::string("0.") + std::string(places, '0');
    Big intPart = shiftRight(f.mag, B);
    Big rem = subBig(f.mag, shiftLeft(intPart, B));
    std::vector<int> digits;
    for (int i = 0; i < places + 1; ++i) {
        rem = mulSmall(rem, 10);
        Big d = shiftRight(rem, B);
        int dig = d.isZero() ? 0 : (int)d.w[0];
        digits.push_back(dig);
        rem = subBig(rem, shiftLeft(d, B));
    }
    // Round using extra digit.
    int carry = 0;
    if (digits.back() >= 5) carry = 1;
    digits.pop_back();
    for (int i = (int)digits.size() - 1; i >= 0 && carry; --i) {
        ++digits[i];
        if (digits[i] == 10) { digits[i] = 0; carry = 1; } else carry = 0;
    }
    if (carry) intPart = addBig(intPart, Big{std::vector<std::uint32_t>{1}});
    std::string out;
    if (f.sign < 0) out += '-';
    out += bigToDecimalString(intPart);
    out += '.';
    for (int d : digits) out += (char)('0' + d);
    return out;
}

static void evalOrbit(const Fixed& a, int N, Fixed& xOut, Fixed& dOut) {
    Fixed x = Fixed(); // 0
    Fixed d = Fixed(); // 0
    Fixed one = fixedFromInt(1);
    Fixed four = fixedFromInt(4);
    for (int i = 0; i < N; ++i) {
        Fixed x2 = mulFixed(x, x);
        Fixed x4 = mulFixed(x2, x2);
        Fixed x3 = mulFixed(x2, x);
        // d_next = -x4 - 4*a*x3*d
        Fixed t = mulFixed(x3, d);
        t = mulFixed(t, a);
        t = mulFixed(t, four);
        Fixed dn = addFixed(mulFixed(fixedFromInt(-1), x4), mulFixed(fixedFromInt(-1), t));
        Fixed xn = subFixed(one, mulFixed(a, x4));
        x = xn;
        d = dn;
    }
    xOut = x;
    dOut = d;
}

int main() {
    std::vector<Fixed> avals;
    avals.push_back(fixedFromInt(1)); // a(1)
    Fixed thresh;
    {
        thresh.sign = 1;
        thresh.mag.w.assign(1, 0);
        thresh.mag.setBit(B - 110);
    }
    for (int n = 2; n <= 10; ++n) {
        Fixed guess;
        if (n == 2) guess = fixedFromDecimal("1.5");
        else if (n == 3) guess = fixedFromDecimal("1.58");
        else {
            Fixed diff = subFixed(avals[n - 2], avals[n - 3]);
            guess = addFixed(avals[n - 2], divFixed(diff, fixedFromDecimal("7.3")));
        }
        Fixed a = guess;
        int N = 1 << n;
        for (int iter = 0; iter < 30; ++iter) {
            Fixed v, der;
            evalOrbit(a, N, v, der);
            Fixed step = divFixed(v, der);
            if (!step.isZero()) step.sign = -step.sign;
            a = addFixed(a, step);
            if (step.isZero() || cmpBig(step.mag, thresh.mag) < 0) break;
        }
        avals.push_back(a);
    }

    // deltas for n=3..10: (a(n-1)-a(n-2))/(a(n)-a(n-1))
    std::vector<Fixed> deltas;
    for (int n = 3; n <= 10; ++n) {
        Fixed num = subFixed(avals[n - 2], avals[n - 3]);
        Fixed den = subFixed(avals[n - 1], avals[n - 2]);
        deltas.push_back(divFixed(num, den));
    }
    // Limit of delta: fit delta_n = L + C*rho^n using last three deltas.
    Fixed d8 = deltas[5]; // delta(8)
    Fixed d9 = deltas[6]; // delta(9)
    Fixed d10 = deltas[7]; // delta(10)
    Fixed rho = divFixed(subFixed(d10, d9), subFixed(d9, d8));
    // L = d10 - (d10-d9)*rho/(rho-1)
    Fixed denom = subFixed(rho, fixedFromInt(1));
    Fixed deltaLimit = subFixed(d10, divFixed(mulFixed(subFixed(d10, d9), rho), denom));
    // Limit of a: a10 + d10/(L-1)
    Fixed dlast = subFixed(avals[9], avals[8]);
    Fixed limitA = addFixed(avals[9], divFixed(dlast, subFixed(deltaLimit, fixedFromInt(1))));

    std::ofstream out("steps.csv");
    out << "n,a,delta\n";
    for (int n = 1; n <= 10; ++n) {
        std::string ds = "0";
        if (n >= 3) ds = fixedToDecimal(deltas[n - 3], 15);
        out << n << ',' << fixedToDecimal(avals[n - 1], 30) << ',' << ds << '\n';
    }
    out.close();

    std::ofstream js("results.json");
    js << "{\"delta\": " << fixedToDecimal(deltaLimit, 10)
       << ", \"limit\": " << fixedToDecimal(limitA, 15) << "}\n";
    js.close();
    return 0;
}
