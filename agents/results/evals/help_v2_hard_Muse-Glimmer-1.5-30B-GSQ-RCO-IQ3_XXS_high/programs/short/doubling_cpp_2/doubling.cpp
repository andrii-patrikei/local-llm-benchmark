#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

const uint32_t BASE = 1000000000u;
const int K = 10;
const int LIMBS = 12;
const int DIGITS = 90;

struct Fixed {
    bool neg = false;
    uint32_t d[LIMBS] = {};
};

bool isZeroMag(const Fixed &a) {
    for (int i = 0; i < LIMBS; ++i) {
        if (a.d[i] != 0) return false;
    }
    return true;
}

int signum(const Fixed &a) {
    if (isZeroMag(a)) return 0;
    return a.neg ? -1 : 1;
}

int cmpMag(const Fixed &a, const Fixed &b) {
    for (int i = LIMBS - 1; i >= 0; --i) {
        if (a.d[i] != b.d[i]) return a.d[i] < b.d[i] ? -1 : 1;
    }
    return 0;
}

int cmpSigned(const Fixed &a, const Fixed &b) {
    int sa = signum(a);
    int sb = signum(b);
    if (sa != sb) return sa < sb ? -1 : 1;
    if (sa == 0) return 0;
    int c = cmpMag(a, b);
    return sa > 0 ? c : -c;
}

Fixed makeZero() {
    return Fixed();
}

Fixed makeOne() {
    Fixed r;
    r.neg = false;
    r.d[K] = 1;
    return r;
}

Fixed addMag(const Fixed &a, const Fixed &b) {
    Fixed r;
    r.neg = false;
    uint64_t carry = 0;
    for (int i = 0; i < LIMBS; ++i) {
        uint64_t cur = (uint64_t)a.d[i] + (uint64_t)b.d[i] + carry;
        r.d[i] = (uint32_t)(cur % BASE);
        carry = cur / BASE;
    }
    return r;
}

Fixed subMag(const Fixed &a, const Fixed &b) {
    // requires magnitude(a) >= magnitude(b)
    Fixed r;
    r.neg = false;
    int64_t borrow = 0;
    for (int i = 0; i < LIMBS; ++i) {
        int64_t cur = (int64_t)a.d[i] - borrow - (int64_t)b.d[i];
        if (cur < 0) {
            cur += (int64_t)BASE;
            borrow = 1;
        } else {
            borrow = 0;
        }
        r.d[i] = (uint32_t)cur;
    }
    return r;
}

Fixed addSigned(const Fixed &a, const Fixed &b) {
    if (a.neg == b.neg) {
        Fixed r = addMag(a, b);
        r.neg = a.neg && !isZeroMag(r);
        return r;
    }
    int c = cmpMag(a, b);
    if (c == 0) return makeZero();
    if (c > 0) {
        Fixed r = subMag(a, b);
        r.neg = a.neg;
        return r;
    }
    Fixed r = subMag(b, a);
    r.neg = b.neg;
    return r;
}

Fixed subSigned(const Fixed &a, const Fixed &b) {
    Fixed nb = b;
    if (!isZeroMag(nb)) nb.neg = !nb.neg;
    return addSigned(a, nb);
}

Fixed mulMag(const Fixed &a, const Fixed &b) {
    uint32_t prod[24] = {};
    for (int i = 0; i < LIMBS; ++i) {
        if (a.d[i] == 0) continue;
        uint64_t carry = 0;
        for (int j = 0; j < LIMBS; ++j) {
            uint64_t cur = (uint64_t)a.d[i] * (uint64_t)b.d[j] + (uint64_t)prod[i + j] + carry;
            prod[i + j] = (uint32_t)(cur % BASE);
            carry = cur / BASE;
        }
        int k = i + LIMBS;
        while (carry != 0) {
            uint64_t cur = (uint64_t)prod[k] + carry;
            prod[k] = (uint32_t)(cur % BASE);
            carry = cur / BASE;
            ++k;
        }
    }
    Fixed r;
    r.neg = false;
    for (int t = 0; t < LIMBS; ++t) {
        r.d[t] = prod[K + t];
    }
    return r;
}

Fixed mulSigned(const Fixed &a, const Fixed &b) {
    Fixed r = mulMag(a, b);
    r.neg = (a.neg != b.neg) && !isZeroMag(r);
    return r;
}

Fixed divBySmall(const Fixed &a, uint32_t divisor) {
    Fixed r;
    r.neg = a.neg && !isZeroMag(a);
    uint64_t rem = 0;
    for (int i = LIMBS - 1; i >= 0; --i) {
        uint64_t cur = rem * (uint64_t)BASE + (uint64_t)a.d[i];
        r.d[i] = (uint32_t)(cur / divisor);
        rem = cur % divisor;
    }
    if (isZeroMag(r)) r.neg = false;
    return r;
}

Fixed midpoint(const Fixed &lo, const Fixed &hi) {
    Fixed s = addSigned(lo, hi);
    return divBySmall(s, 2);
}

Fixed parseDecimal(const std::string &s) {
    bool neg = false;
    std::size_t pos = 0;
    if (!s.empty() && s[0] == '-') {
        neg = true;
        pos = 1;
    }
    std::size_t dot = s.find('.', pos);
    std::string intPart;
    std::string fracPart;
    if (dot == std::string::npos) {
        intPart = s.substr(pos);
        fracPart = "";
    } else {
        intPart = s.substr(pos, dot - pos);
        fracPart = s.substr(dot + 1);
    }
    if (intPart.empty()) intPart = "0";
    if ((int)fracPart.size() < DIGITS) {
        fracPart += std::string((std::size_t)(DIGITS - (int)fracPart.size()), '0');
    } else if ((int)fracPart.size() > DIGITS) {
        fracPart = fracPart.substr(0, (std::size_t)DIGITS);
    }
    std::string all = intPart + fracPart;
    Fixed r;
    r.neg = neg;
    int idx = 0;
    int right = (int)all.size();
    while (right > 0) {
        int len = std::min(9, right);
        uint32_t val = 0;
        for (int t = right - len; t < right; ++t) {
            val = val * 10u + (uint32_t)(all[(std::size_t)t] - '0');
        }
        if (idx < LIMBS) r.d[idx] = val;
        ++idx;
        right -= len;
    }
    if (isZeroMag(r)) r.neg = false;
    return r;
}

std::string format30(const Fixed &a) {
    int hi = LIMBS - 1;
    while (hi > 0 && a.d[hi] == 0) --hi;
    std::string s = std::to_string(a.d[hi]);
    for (int i = hi - 1; i >= 0; --i) {
        std::string chunk = std::to_string(a.d[i]);
        s += std::string((std::size_t)(9 - (int)chunk.size()), '0') + chunk;
    }
    std::string intPart;
    std::string frac;
    if ((int)s.size() <= DIGITS) {
        intPart = "0";
        frac = std::string((std::size_t)(DIGITS - (int)s.size()), '0') + s;
    } else {
        intPart = s.substr(0, (std::size_t)((int)s.size() - DIGITS));
        frac = s.substr((std::size_t)((int)s.size() - DIGITS));
    }
    std::string frac30 = frac.substr(0, 30);
    char next = frac.size() > 30 ? frac[30] : '0';
    if (next >= '5') {
        int carry = 1;
        for (int i = 29; i >= 0 && carry != 0; --i) {
            int digit = (frac30[(std::size_t)i] - '0') + carry;
            if (digit >= 10) {
                frac30[(std::size_t)i] = '0';
                carry = 1;
            } else {
                frac30[(std::size_t)i] = (char)('0' + digit);
                carry = 0;
            }
        }
        if (carry != 0) {
            int carry2 = 1;
            for (int i = (int)intPart.size() - 1; i >= 0 && carry2 != 0; --i) {
                int digit = (intPart[(std::size_t)i] - '0') + carry2;
                if (digit >= 10) {
                    intPart[(std::size_t)i] = '0';
                    carry2 = 1;
                } else {
                    intPart[(std::size_t)i] = (char)('0' + digit);
                    carry2 = 0;
                }
            }
            if (carry2 != 0) intPart = "1" + intPart;
        }
    }
    return intPart + "." + frac30;
}

long double toLongDouble(const Fixed &a) {
    long double v = 0.0L;
    for (int i = LIMBS - 1; i >= 0; --i) {
        v = v * (long double)BASE + (long double)a.d[i];
    }
    long double scale = 1.0L;
    for (int i = 0; i < K; ++i) scale *= (long double)BASE;
    if (a.neg) v = -v;
    return v / scale;
}

Fixed evalF(const Fixed &a, int steps) {
    Fixed one = makeOne();
    Fixed x = makeZero();
    for (int i = 0; i < steps; ++i) {
        Fixed x2 = mulSigned(x, x);
        Fixed x4 = mulSigned(x2, x2);
        Fixed prod = mulSigned(a, x4);
        x = subSigned(one, prod);
    }
    return x;
}

int main() {
    const int NMAX = 15;
    std::vector<Fixed> avals;
    avals.reserve((std::size_t)NMAX);
    avals.push_back(makeOne()); // a(1) = 1

    for (int n = 2; n <= NMAX; ++n) {
        int steps = 1 << n;
        Fixed prev = avals.back();
        Fixed step;
        if (n == 2) {
            step = parseDecimal("0.01");
        } else {
            Fixed prev2 = avals[avals.size() - 2];
            Fixed diff = subSigned(prev, prev2);
            step = divBySmall(diff, 50);
        }
        Fixed a_candidate = addSigned(prev, step);
        Fixed prev_x = evalF(a_candidate, steps);
        Fixed lo;
        Fixed hi;
        Fixed flo;
        bool found = false;
        while (!found) {
            Fixed a_next = addSigned(a_candidate, step);
            Fixed x_next = evalF(a_next, steps);
            if (signum(x_next) == 0) {
                lo = a_next;
                hi = a_next;
                found = true;
            } else if (signum(x_next) != signum(prev_x)) {
                lo = a_candidate;
                hi = a_next;
                flo = prev_x;
                found = true;
            } else {
                a_candidate = a_next;
                prev_x = x_next;
            }
        }
        if (!(signum(lo) == 0 && cmpSigned(lo, hi) == 0)) {
            for (int iter = 0; iter < 110; ++iter) {
                Fixed mid = midpoint(lo, hi);
                Fixed fm = evalF(mid, steps);
                int s = signum(fm);
                if (s == 0) {
                    lo = mid;
                    hi = mid;
                    break;
                } else if (s == signum(flo)) {
                    lo = mid;
                    flo = fm;
                } else {
                    hi = mid;
                }
            }
        }
        avals.push_back(midpoint(lo, hi));
    }

    // delta(n) for n = 3..NMAX
    std::vector<long double> deltas((std::size_t)NMAX + 1, 0.0L);
    for (int n = 3; n <= NMAX; ++n) {
        Fixed diff_prev = subSigned(avals[(std::size_t)(n - 2)], avals[(std::size_t)(n - 3)]);
        Fixed diff_curr = subSigned(avals[(std::size_t)(n - 1)], avals[(std::size_t)(n - 2)]);
        deltas[(std::size_t)n] = toLongDouble(diff_prev) / toLongDouble(diff_curr);
    }

    {
        std::ofstream out("steps.csv");
        out << "n,a,delta\n";
        for (int n = 1; n <= 10; ++n) {
            out << n << ',' << format30(avals[(std::size_t)(n - 1)]) << ',';
            if (n < 3) {
                out << "0\n";
            } else {
                out << std::fixed << std::setprecision(15) << deltas[(std::size_t)n] << "\n";
            }
        }
    }

    long double delta_last = deltas[(std::size_t)NMAX];
    long double delta_prev = deltas[(std::size_t)(NMAX - 1)];
    long double delta_prev2 = deltas[(std::size_t)(NMAX - 2)];
    long double ratio = (delta_last - delta_prev) / (delta_prev - delta_prev2);
    long double delta_lim = delta_last + (delta_last - delta_prev) * ratio / (1.0L - ratio);
    Fixed diff_last = subSigned(avals[(std::size_t)(NMAX - 1)], avals[(std::size_t)(NMAX - 2)]);
    long double limit_est = toLongDouble(avals[(std::size_t)(NMAX - 1)]) +
                           toLongDouble(diff_last) / (delta_lim - 1.0L);

    {
        std::ofstream out("results.json");
        out << "{\"delta\": " << std::fixed << std::setprecision(15) << delta_lim
            << ", \"limit\": " << std::fixed << std::setprecision(15) << limit_est << "}\n";
    }
    return 0;
}
