#include <cstdint>
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <cmath>

using Big = std::vector<std::uint64_t>;
const int PREC = 200;

static void normalize(Big &a) {
    while (!a.empty() && a.back() == 0) a.pop_back();
}
static int cmpBig(const Big &a, const Big &b) {
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    for (std::size_t i = a.size(); i > 0; --i) {
        if (a[i - 1] != b[i - 1]) return a[i - 1] < b[i - 1] ? -1 : 1;
    }
    return 0;
}
static Big addBig(const Big &a, const Big &b) {
    Big r;
    std::size_t n = a.size() > b.size() ? a.size() : b.size();
    r.reserve(n + 1);
    unsigned __int128 carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
        unsigned __int128 s = static_cast<unsigned __int128>(i < a.size() ? a[i] : 0ULL) + static_cast<unsigned __int128>(i < b.size() ? b[i] : 0ULL) + carry;
        r.push_back(static_cast<std::uint64_t>(s));
        carry = s >> 64;
    }
    if (carry) r.push_back(static_cast<std::uint64_t>(carry));
    normalize(r);
    return r;
}
static Big subBig(const Big &a, const Big &b) { // a >= b
    Big r;
    r.reserve(a.size());
    bool borrow = false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        unsigned __int128 av = a[i];
        unsigned __int128 bv = i < b.size() ? b[i] : 0ULL;
        bool nextBorrow = av < bv + (borrow ? 1ULL : 0ULL);
        unsigned __int128 v = av - bv - (borrow ? 1ULL : 0ULL);
        r.push_back(static_cast<std::uint64_t>(v));
        borrow = nextBorrow;
    }
    normalize(r);
    return r;
}
static Big mulBig(const Big &a, const Big &b) {
    if (a.empty() || b.empty()) return Big();
    Big r(a.size() + b.size(), 0ULL);
    for (std::size_t i = 0; i < a.size(); ++i) {
        unsigned __int128 carry = 0;
        for (std::size_t j = 0; j < b.size(); ++j) {
            unsigned __int128 cur = static_cast<unsigned __int128>(a[i]) * b[j] + r[i + j] + carry;
            r[i + j] = static_cast<std::uint64_t>(cur);
            carry = cur >> 64;
        }
        std::size_t k = i + b.size();
        while (carry) {
            unsigned __int128 cur = static_cast<unsigned __int128>(r[k]) + carry;
            r[k] = static_cast<std::uint64_t>(cur);
            carry = cur >> 64;
            ++k;
        }
    }
    normalize(r);
    return r;
}
static Big mulSmall(const Big &a, std::uint64_t m) {
    if (a.empty() || m == 0) return Big();
    Big r;
    r.reserve(a.size() + 1);
    unsigned __int128 carry = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        unsigned __int128 cur = static_cast<unsigned __int128>(a[i]) * m + carry;
        r.push_back(static_cast<std::uint64_t>(cur));
        carry = cur >> 64;
    }
    if (carry) r.push_back(static_cast<std::uint64_t>(carry));
    normalize(r);
    return r;
}
static Big divSmall(const Big &a, std::uint64_t d, std::uint64_t &rem) {
    Big r(a.size());
    unsigned __int128 cur = 0;
    for (std::size_t i = a.size(); i > 0; --i) {
        cur = (cur << 64) | a[i - 1];
        r[i - 1] = static_cast<std::uint64_t>(cur / d);
        cur %= d;
    }
    rem = static_cast<std::uint64_t>(cur);
    normalize(r);
    return r;
}
static Big shiftLeft(const Big &a, int bits) {
    if (a.empty()) return Big();
    int words = bits / 64;
    int rem = bits % 64;
    Big r(a.size() + words + 1, 0ULL);
    for (std::size_t i = 0; i < a.size(); ++i) {
        r[i + words] |= static_cast<std::uint64_t>(a[i] << rem);
        if (rem && i + words + 1 < r.size())
            r[i + words + 1] |= static_cast<std::uint64_t>(a[i] >> (64 - rem));
    }
    normalize(r);
    return r;
}
static Big shiftRight(const Big &a, int bits) {
    if (a.empty()) return Big();
    int words = bits / 64;
    int rem = bits % 64;
    if (static_cast<int>(words) >= static_cast<int>(a.size())) return Big();
    Big r(a.size() - words);
    for (std::size_t i = 0; i < r.size(); ++i) {
        std::uint64_t lo = a[i + words] >> rem;
        std::uint64_t hi = rem && i + words + 1 < a.size() ? static_cast<std::uint64_t>(a[i + words + 1] << (64 - rem)) : 0ULL;
        r[i] = lo | hi;
    }
    normalize(r);
    return r;
}

static int evalSign(const Big &aMag, int N) {
    Big one = shiftLeft(Big{1ULL}, PREC);
    Big xMag; // 0
    int xSign = 0;
    for (int i = 0; i < N; ++i) {
        if (xSign == 0) {
            xSign = 1;
            xMag = one;
            continue;
        }
        Big x2 = mulBig(xMag, xMag);
        Big x4 = mulBig(x2, x2);
        Big term = shiftRight(mulBig(aMag, x4), 4 * PREC);
        if (cmpBig(term, one) <= 0) {
            Big d = subBig(one, term);
            if (d.empty()) { xSign = 0; xMag = Big(); }
            else { xSign = 1; xMag = d; }
        } else {
            xSign = -1;
            xMag = subBig(term, one);
        }
    }
    return xSign;
}

static Big bisectRoot(const Big &loIn, const Big &hiIn, int N, int floSign) {
    Big lo = loIn;
    Big hi = hiIn;
    Big threshold = shiftLeft(Big{1ULL}, 100);
    while (cmpBig(subBig(hi, lo), threshold) > 0) {
        Big mid = shiftRight(addBig(lo, hi), 1);
        if (cmpBig(mid, lo) == 0 || cmpBig(mid, hi) == 0) break;
        int fm = evalSign(mid, N);
        if (fm == 0) return mid;
        if ((fm < 0) == (floSign < 0)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return shiftRight(addBig(lo, hi), 1);
}

static std::string bigToDecimalString(Big a) {
    if (a.empty()) return "0";
    std::string digits;
    while (!a.empty()) {
        std::uint64_t rem = 0;
        a = divSmall(a, 10ULL, rem);
        digits.push_back(static_cast<char>('0' + rem));
    }
    return std::string(digits.rbegin(), digits.rend());
}

static std::string formatA(const Big &aMag) {
    Big scaled = mulSmall(mulSmall(aMag, 1000000000000000ULL), 1000000000000000ULL);
    Big dec = shiftRight(scaled, PREC);
    std::string s = bigToDecimalString(dec);
    if (s.size() <= 30) {
        return "0." + std::string(30 - s.size(), '0') + s;
    }
    return s.substr(0, s.size() - 30) + "." + s.substr(s.size() - 30);
}

static std::string formatDelta(const Big &num, const Big &den) {
    // integer part 0..9, then 15 digits
    int intPart = 0;
    Big rem = num;
    for (int k = 9; k >= 1; --k) {
        if (cmpBig(mulSmall(den, static_cast<std::uint64_t>(k)), rem) <= 0) { intPart = k; break; }
    }
    if (intPart) rem = subBig(rem, mulSmall(den, static_cast<std::uint64_t>(intPart)));
    std::string out = std::to_string(intPart) + ".";
    for (int i = 0; i < 15; ++i) {
        rem = mulSmall(rem, 10ULL);
        int digit = 0;
        for (int k = 9; k >= 1; --k) {
            if (cmpBig(mulSmall(den, static_cast<std::uint64_t>(k)), rem) <= 0) { digit = k; break; }
        }
        if (digit) rem = subBig(rem, mulSmall(den, static_cast<std::uint64_t>(digit)));
        out.push_back(static_cast<char>('0' + digit));
    }
    return out;
}

static long double toLongDouble(const Big &a) {
    long double v = 0.0L;
    for (std::size_t i = 0; i < a.size(); ++i) {
        v += std::ldexpl(static_cast<long double>(a[i]), static_cast<int>(64 * i) - PREC);
    }
    return v;
}

int main() {
    const int MAXN = 14;
    std::vector<Big> avals;
    Big prev; // 0
    Big gapPrev = shiftLeft(Big{1ULL}, PREC); // 1
    for (int n = 1; n <= MAXN; ++n) {
        int N = 1 << n;
        std::uint64_t rem = 0;
        Big step = divSmall(gapPrev, 50ULL, rem);
        Big a = addBig(prev, step);
        int f0 = evalSign(a, N);
        Big root;
        bool found = false;
        for (int iter = 0; iter < 10000 && !found; ++iter) {
            Big nxt = addBig(a, step);
            int f1 = evalSign(nxt, N);
            if (f1 == 0) {
                root = nxt;
                found = true;
            } else if (f0 != 0 && ((f0 < 0) != (f1 < 0))) {
                root = bisectRoot(a, nxt, N, f0);
                found = true;
            } else {
                a = nxt;
                f0 = f1;
            }
        }
        if (!found) return 1;
        avals.push_back(root);
        gapPrev = subBig(root, prev);
        prev = root;
    }
    {
        std::ofstream out("steps.csv");
        out << "n,a,delta\n";
        for (int i = 0; i < 10; ++i) {
            out << (i + 1) << "," << formatA(avals[i]) << ",";
            if (i < 2) {
                out << "0\n";
            } else {
                Big num = subBig(avals[i - 1], avals[i - 2]);
                Big den = subBig(avals[i], avals[i - 1]);
                out << formatDelta(num, den) << "\n";
            }
        }
    }
    // Extrapolate limits using last deltas (long double)
    std::vector<long double> av;
    for (const Big &b : avals) av.push_back(toLongDouble(b));
    auto deltaLD = [&](int n) { return (av[n - 2] - av[n - 3]) / (av[n - 1] - av[n - 2]); };
    long double d12 = deltaLD(12);
    long double d13 = deltaLD(13);
    long double d14 = deltaLD(14);
    long double r = (d14 - d13) / (d13 - d12);
    long double deltaLimit = d14 + (d14 - d13) * r / (1.0L - r);
    long double limit = av[13] + (av[13] - av[12]) / (deltaLimit - 1.0L);
    {
        std::ofstream out("results.json");
        out << std::fixed << std::setprecision(15);
        out << "{\"delta\": " << deltaLimit << ", \"limit\": " << limit << "}\n";
    }
    return 0;
}
