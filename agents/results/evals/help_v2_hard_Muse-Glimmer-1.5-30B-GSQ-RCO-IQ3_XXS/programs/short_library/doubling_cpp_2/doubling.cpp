#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <cmath>

namespace {

struct Dec {
    int sign = 0; // -1, 0, 1
    std::vector<std::uint32_t> d; // little-endian base 1e9, no leading zeros
};

void normalize(Dec &a) {
    while (!a.d.empty() && a.d.back() == 0) a.d.pop_back();
    if (a.d.empty()) a.sign = 0;
}

int cmpMag(const std::vector<std::uint32_t> &a, const std::vector<std::uint32_t> &b) {
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    for (std::size_t i = a.size(); i-- > 0;) {
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    }
    return 0;
}

std::vector<std::uint32_t> addMag(const std::vector<std::uint32_t> &a,
                                  const std::vector<std::uint32_t> &b) {
    std::vector<std::uint32_t> r;
    std::size_t n = std::max(a.size(), b.size());
    std::uint64_t carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
        std::uint64_t av = i < a.size() ? a[i] : 0;
        std::uint64_t bv = i < b.size() ? b[i] : 0;
        std::uint64_t s = av + bv + carry;
        r.push_back(static_cast<std::uint32_t>(s % 1000000000ULL));
        carry = s / 1000000000ULL;
    }
    if (carry) r.push_back(static_cast<std::uint32_t>(carry));
    return r;
}

std::vector<std::uint32_t> subMag(const std::vector<std::uint32_t> &a,
                                  const std::vector<std::uint32_t> &b) {
    // requires a >= b
    std::vector<std::uint32_t> r;
    std::int64_t borrow = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        std::int64_t av = static_cast<std::int64_t>(a[i]) - borrow;
        std::int64_t bv = i < b.size() ? static_cast<std::int64_t>(b[i]) : 0;
        if (av < bv) {
            av += 1000000000LL;
            borrow = 1;
        } else {
            borrow = 0;
        }
        r.push_back(static_cast<std::uint32_t>(av - bv));
    }
    while (!r.empty() && r.back() == 0) r.pop_back();
    return r;
}

std::vector<std::uint32_t> mulMag(const std::vector<std::uint32_t> &a,
                                  const std::vector<std::uint32_t> &b) {
    if (a.empty() || b.empty()) return {};
    std::vector<std::uint64_t> tmp(a.size() + b.size(), 0);
    for (std::size_t i = 0; i < a.size(); ++i) {
        std::uint64_t carry = 0;
        for (std::size_t j = 0; j < b.size(); ++j) {
            std::uint64_t cur = tmp[i + j] + static_cast<std::uint64_t>(a[i]) * b[j] + carry;
            tmp[i + j] = cur % 1000000000ULL;
            carry = cur / 1000000000ULL;
        }
        tmp[i + b.size()] += carry;
    }
    std::vector<std::uint32_t> r;
    for (std::uint64_t v : tmp) r.push_back(static_cast<std::uint32_t>(v));
    while (!r.empty() && r.back() == 0) r.pop_back();
    return r;
}

Dec makeFromMag(int sign, std::vector<std::uint32_t> mag) {
    Dec r;
    r.sign = sign;
    r.d = std::move(mag);
    normalize(r);
    return r;
}

Dec fromInt(std::int64_t v) {
    if (v == 0) return Dec{};
    Dec r;
    r.sign = v > 0 ? 1 : -1;
    std::uint64_t av = v > 0 ? static_cast<std::uint64_t>(v) : static_cast<std::uint64_t>(-v);
    // value = av * 10^63 = av * (1e9)^7
    r.d.assign(7, 0);
    r.d.push_back(static_cast<std::uint32_t>(av));
    normalize(r);
    return r;
}

Dec power10Mag(int e) {
    // integer 10^e as raw mag
    std::vector<std::uint32_t> mag(static_cast<std::size_t>(e / 9) + 1, 0);
    std::uint32_t v = 1;
    for (int i = 0; i < e % 9; ++i) v *= 10;
    mag[static_cast<std::size_t>(e / 9)] = v;
    Dec r;
    r.sign = 1;
    r.d = mag;
    return r;
}

Dec addDec(const Dec &a, const Dec &b) {
    if (a.sign == 0) return b;
    if (b.sign == 0) return a;
    if (a.sign == b.sign) {
        return makeFromMag(a.sign, addMag(a.d, b.d));
    }
    int c = cmpMag(a.d, b.d);
    if (c == 0) return Dec{};
    if (c > 0) return makeFromMag(a.sign, subMag(a.d, b.d));
    return makeFromMag(b.sign, subMag(b.d, a.d));
}

Dec subDec(const Dec &a, const Dec &b) {
    Dec nb = b;
    nb.sign = -nb.sign;
    return addDec(a, nb);
}

Dec mulDec(const Dec &a, const Dec &b) {
    if (a.sign == 0 || b.sign == 0) return Dec{};
    std::vector<std::uint32_t> p = mulMag(a.d, b.d);
    if (p.size() <= 7) return Dec{};
    std::vector<std::uint32_t> q(p.begin() + 7, p.end());
    return makeFromMag(a.sign * b.sign, q);
}

Dec divSmall(const Dec &a, std::uint32_t divisor) {
    if (a.sign == 0) return Dec{};
    std::vector<std::uint32_t> q(a.d.size(), 0);
    std::uint64_t rem = 0;
    for (std::size_t i = a.d.size(); i-- > 0;) {
        std::uint64_t cur = rem * 1000000000ULL + a.d[i];
        q[i] = static_cast<std::uint32_t>(cur / divisor);
        rem = cur % divisor;
    }
    return makeFromMag(a.sign, q);
}

Dec orbit(const Dec &a, int steps) {
    Dec x;
    const Dec one = fromInt(1);
    for (int i = 0; i < steps; ++i) {
        Dec x2 = mulDec(x, x);
        Dec x4 = mulDec(x2, x2);
        Dec term = mulDec(a, x4);
        x = subDec(one, term);
    }
    return x;
}

long double toLongDouble(const Dec &a) {
    if (a.sign == 0) return 0.0L;
    long double v = 0.0L;
    long double pw = 1.0L;
    for (std::uint32_t limb : a.d) {
        v += static_cast<long double>(limb) * pw;
        pw *= 1000000000.0L;
    }
    v /= 1.0e63L;
    return static_cast<long double>(a.sign) * v;
}

std::string decimalString30(const Dec &a) {
    // value with exactly 30 fractional digits, truncated
    std::string digits;
    for (std::size_t i = a.d.size(); i-- > 0;) {
        std::string part = std::to_string(a.d[i]);
        if (i + 1 < a.d.size()) {
            digits += std::string(9 - part.size(), '0') + part;
        } else {
            digits += part;
        }
    }
    // digits is mag in decimal; pad to at least 63
    if (digits.size() < 63) digits = std::string(63 - digits.size(), '0') + digits;
    std::string intPart, fracPart;
    if (digits.size() > 63) {
        intPart = digits.substr(0, digits.size() - 63);
        fracPart = digits.substr(digits.size() - 63);
    } else {
        intPart = "0";
        fracPart = digits;
    }
    std::string out = (a.sign < 0 ? "-" : "") + intPart + "." + fracPart.substr(0, 30);
    return out;
}

} // namespace

int main() {
    std::vector<Dec> avals;
    avals.push_back(fromInt(1)); // a(1)
    Dec gap;
    bool haveGap = false;
    for (int n = 2; n <= 12; ++n) {
        int steps = 1 << n;
        Dec step;
        if (n == 2) {
            step = divSmall(fromInt(1), 100);
        } else {
            step = divSmall(gap, 50);
        }
        Dec prevx = addDec(avals.back(), step);
        Dec prevv = orbit(prevx, steps);
        Dec hi;
        Dec lo = prevx;
        int guard = 0;
        while (true) {
            if (++guard > 10000) return 1;
            hi = addDec(lo, step);
            Dec v = orbit(hi, steps);
            if (prevv.sign * v.sign < 0) break;
            lo = hi;
            prevv = v;
        }
        Dec flo = prevv;
        Dec target = power10Mag(63 - (n <= 10 ? 32 : 20));
        while (true) {
            Dec width = subDec(hi, lo);
            if (cmpMag(width.d, target.d) <= 0) break;
            Dec mid = divSmall(addDec(lo, hi), 2);
            Dec fm = orbit(mid, steps);
            if (fm.sign == 0) {
                lo = mid;
                hi = mid;
                break;
            }
            if (flo.sign * fm.sign < 0) {
                hi = mid;
            } else {
                lo = mid;
                flo = fm;
            }
        }
        Dec root = divSmall(addDec(lo, hi), 2);
        gap = subDec(root, avals.back());
        avals.push_back(root);
        haveGap = true;
        (void)haveGap;
    }

    // steps.csv for n=1..10
    {
        std::ofstream out("steps.csv");
        out << "n,a,delta\n";
        for (int n = 1; n <= 10; ++n) {
            long double delta = 0.0L;
            if (n >= 3) {
                long double num = toLongDouble(subDec(avals[n - 2], avals[n - 3]));
                long double den = toLongDouble(subDec(avals[n - 1], avals[n - 2]));
                delta = num / den;
            }
            out << n << ',' << decimalString30(avals[n - 1]) << ','
                << std::fixed << std::setprecision(15) << static_cast<double>(delta) << '\n';
            out.unsetf(std::ios::floatfield);
        }
    }

    // Extrapolate limits from a(10), a(11), a(12).
    auto gapLD = [&](int k) { // gap_k = a(k) - a(k-1), k >= 2
        return toLongDouble(subDec(avals[k - 1], avals[k - 2]));
    };
    long double g9 = gapLD(9);
    long double g10 = gapLD(10);
    long double g11 = gapLD(11);
    long double g12 = gapLD(12);
    long double d10 = g9 / g10;
    long double d11 = g10 / g11;
    long double d12 = g11 / g12;
    long double deltaLimit = d12;
    long double ratio = (d11 - d10) != 0.0L ? (d12 - d11) / (d11 - d10) : 0.0L;
    if (ratio > 0.0L && ratio < 1.0L) {
        deltaLimit = d12 + (d12 - d11) * ratio / (1.0L - ratio);
    }
    long double limit = toLongDouble(avals[11]) + g12 / (deltaLimit - 1.0L);
    {
        std::ofstream out("results.json");
        out << "{\"delta\": " << std::fixed << std::setprecision(15)
            << static_cast<double>(deltaLimit) << ", \"limit\": "
            << std::fixed << std::setprecision(15)
            << static_cast<double>(limit) << "}\n";
    }
    return 0;
}
