#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

// Fixed-point numbers: value = sign * magnitude * 2^-256, magnitude in 5 limbs.
struct Fixed {
    int sign = 0;
    std::array<unsigned long long, 5> m{};
};

static int cmpMag(const Fixed &a, const Fixed &b) {
    for (int i = 4; i >= 0; --i) {
        if (a.m[i] != b.m[i]) return a.m[i] > b.m[i] ? 1 : -1;
    }
    return 0;
}

static Fixed addMag(const Fixed &a, const Fixed &b) {
    Fixed r;
    r.sign = 1;
    unsigned __int128 carry = 0;
    for (int i = 0; i < 5; ++i) {
        unsigned __int128 s = (unsigned __int128)a.m[i] + b.m[i] + carry;
        r.m[i] = (unsigned long long)s;
        carry = s >> 64;
    }
    // Overflow beyond 320 bits is ignored; values stay far below that.
    return r;
}

static Fixed subMag(const Fixed &a, const Fixed &b) {
    Fixed r;
    r.sign = 1;
    long long borrow = 0;
    for (int i = 0; i < 5; ++i) {
        unsigned __int128 av = a.m[i];
        unsigned __int128 bv = (unsigned __int128)b.m[i] + (unsigned __int128)borrow;
        if (av >= bv) {
            r.m[i] = (unsigned long long)(av - bv);
            borrow = 0;
        } else {
            r.m[i] = (unsigned long long)((av + ((unsigned __int128)1 << 64) - bv));
            borrow = 1;
        }
    }
    return r;
}

static Fixed addFixed(const Fixed &a, const Fixed &b) {
    if (a.sign == 0) return b;
    if (b.sign == 0) return a;
    if (a.sign == b.sign) {
        Fixed r = addMag(a, b);
        r.sign = a.sign;
        if (cmpMag(r, r) == 0 && r.m == std::array<unsigned long long, 5>{}) r.sign = 0;
        return r;
    }
    int c = cmpMag(a, b);
    if (c == 0) return Fixed{};
    if (c > 0) {
        Fixed r = subMag(a, b);
        r.sign = a.sign;
        return r;
    }
    Fixed r = subMag(b, a);
    r.sign = b.sign;
    return r;
}

static Fixed negFixed(const Fixed &a) {
    Fixed r = a;
    r.sign = -a.sign;
    return r;
}

static Fixed subFixed(const Fixed &a, const Fixed &b) { return addFixed(a, negFixed(b)); }

static Fixed mulFixed(const Fixed &a, const Fixed &b) {
    if (a.sign == 0 || b.sign == 0) return Fixed{};
    std::array<unsigned __int128, 10> prod{};
    for (int i = 0; i < 5; ++i) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < 5; ++j) {
            unsigned __int128 cur = (unsigned __int128)a.m[i] * b.m[j] + prod[i + j] + carry;
            prod[i + j] = (unsigned __int128)(unsigned long long)cur;
            carry = cur >> 64;
        }
        prod[i + 5] += carry;
    }
    Fixed r;
    r.sign = a.sign * b.sign;
    for (int i = 0; i < 5; ++i) r.m[i] = (unsigned long long)prod[i + 4];
    return r;
}

static Fixed divBySmall(const Fixed &a, unsigned long long d) {
    if (a.sign == 0) return Fixed{};
    Fixed r = a;
    unsigned __int128 rem = 0;
    for (int i = 4; i >= 0; --i) {
        unsigned __int128 cur = (rem << 64) | a.m[i];
        r.m[i] = (unsigned long long)(cur / d);
        rem = cur % d;
    }
    if (cmpMag(r, r) == 0 && r.m == std::array<unsigned long long, 5>{}) r.sign = 0;
    return r;
}

static Fixed shiftRight1(const Fixed &a) {
    if (a.sign == 0) return Fixed{};
    Fixed r = a;
    unsigned long long carry = 0;
    for (int i = 4; i >= 0; --i) {
        unsigned long long newCarry = r.m[i] & 1ULL;
        r.m[i] = (r.m[i] >> 1) | (carry << 63);
        carry = newCarry;
    }
    return r;
}

static Fixed makeOne() {
    Fixed r;
    r.sign = 1;
    r.m[4] = 1;
    return r;
}

static Fixed makeTwo() {
    Fixed r;
    r.sign = 1;
    r.m[4] = 2;
    return r;
}

static Fixed makeDivOfPow2(unsigned long long d) {
    Fixed r;
    r.sign = 1;
    r.m[4] = 1; // 2^256
    return divBySmall(r, d);
}

static long double toLongDouble(const Fixed &a) {
    if (a.sign == 0) return 0.0L;
    long double v = (long double)a.m[4];
    const long double two64 = 18446744073709551616.0L;
    for (int i = 3; i >= 0; --i) v = v * two64 + (long double)a.m[i];
    v = std::ldexpl(v, -256);
    return (long double)a.sign * v;
}

static std::string decimal30(const Fixed &a) {
    unsigned long long ip = a.m[4];
    std::array<unsigned long long, 4> f{};
    for (int i = 0; i < 4; ++i) f[i] = a.m[i];
    std::array<int, 31> digits{};
    for (int k = 0; k < 31; ++k) {
        unsigned __int128 carry = 0;
        for (int i = 0; i < 4; ++i) {
            unsigned __int128 cur = (unsigned __int128)f[i] * 10 + carry;
            f[i] = (unsigned long long)cur;
            carry = cur >> 64;
        }
        digits[k] = (int)carry;
    }
    if (digits[30] >= 5) {
        int carry = 1;
        for (int k = 29; k >= 0 && carry; --k) {
            int v = digits[k] + carry;
            digits[k] = v % 10;
            carry = v / 10;
        }
        if (carry) ++ip;
    }
    std::string out;
    if (a.sign < 0) out += '-';
    out += std::to_string(ip);
    out += '.';
    for (int k = 0; k < 30; ++k) out += char('0' + digits[k]);
    return out;
}

static int orbitSign(const Fixed &a, int n) {
    Fixed x;
    x.sign = 0;
    Fixed one = makeOne();
    int steps = 1 << n;
    for (int i = 0; i < steps; ++i) {
        Fixed x2 = mulFixed(x, x);
        Fixed x4 = mulFixed(x2, x2);
        Fixed ax = mulFixed(a, x4);
        x = subFixed(one, ax);
    }
    return x.sign;
}

static Fixed findNextRoot(int n, const Fixed &prev, const Fixed &prevPrev, bool havePrev) {
    Fixed step;
    if (!havePrev) {
        step = makeDivOfPow2(1000ULL);
    } else {
        Fixed diff = subFixed(prev, prevPrev);
        step = divBySmall(diff, 10ULL);
    }
    Fixed eps = makeDivOfPow2(1000000000000ULL);
    Fixed a = addFixed(prev, eps);
    Fixed two = makeTwo();
    int fa = orbitSign(a, n);
    while (true) {
        Fixed na = addFixed(a, step);
        int fna = orbitSign(na, n);
        if (fa != 0 && fna != 0 && ((fa > 0) != (fna > 0))) {
            Fixed lo = a;
            Fixed hi = na;
            int flo = fa;
            for (int it = 0; it < 110; ++it) {
                Fixed mid = shiftRight1(addFixed(lo, hi));
                if (cmpMag(mid, lo) == 0 || cmpMag(mid, hi) == 0) break;
                int fm = orbitSign(mid, n);
                if (fm == 0) return mid;
                if ((flo > 0) == (fm > 0)) {
                    lo = mid;
                    flo = fm;
                } else {
                    hi = mid;
                }
            }
            return addFixed(lo, shiftRight1(subFixed(hi, lo)));
        }
        if (fna == 0) return na;
        if (cmpMag(na, two) >= 0) return na; // should not happen
        a = na;
        fa = fna;
    }
}

static bool solveLinear(const std::vector<std::vector<long double>> &A,
                        const std::vector<long double> &b, std::vector<long double> &x) {
    int k = (int)b.size();
    std::vector<std::vector<long double>> M(k, std::vector<long double>(k + 1));
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) M[i][j] = A[i][j];
        M[i][k] = b[i];
    }
    for (int c = 0; c < k; ++c) {
        int piv = c;
        for (int r = c + 1; r < k; ++r) {
            if (std::fabs(M[r][c]) > std::fabs(M[piv][c])) piv = r;
        }
        if (std::fabs(M[piv][c]) < 1e-28L) return false;
        std::swap(M[c], M[piv]);
        for (int r = 0; r < k; ++r) {
            if (r != c) {
                long double f = M[r][c] / M[c][c];
                for (int j = c; j <= k; ++j) M[r][j] -= f * M[c][j];
            }
        }
    }
    x.assign(k, 0.0L);
    for (int i = 0; i < k; ++i) x[i] = M[i][k] / M[i][i];
    return true;
}

int main() {
    std::vector<Fixed> avals(13);
    avals[1] = makeOne();
    for (int n = 2; n <= 12; ++n) {
        bool havePrev = n >= 3;
        avals[n] = findNextRoot(n, avals[n - 1], avals[n - 2], havePrev);
    }

    std::vector<long double> ld(13);
    for (int n = 1; n <= 12; ++n) ld[n] = toLongDouble(avals[n]);
    std::vector<long double> deltas(13, 0.0L);
    for (int n = 3; n <= 12; ++n) deltas[n] = (ld[n - 1] - ld[n - 2]) / (ld[n] - ld[n - 1]);

    // Fit a_n = L + C*r^n + D*s^n for n = 8..12 by hill climbing on r,s.
    auto fitResidual = [&](std::array<long double, 2> rs, std::vector<long double> &p) -> long double {
        std::vector<std::vector<long double>> A;
        std::vector<long double> b;
        for (int n = 8; n <= 12; ++n) {
            A.push_back({1.0L, std::pow(rs[0], n), std::pow(rs[1], n)});
            b.push_back(ld[n]);
        }
        int k = 3;
        std::vector<std::vector<long double>> ATA(k, std::vector<long double>(k));
        std::vector<long double> ATb(k);
        for (int i = 0; i < k; ++i) {
            for (int j = 0; j < k; ++j) {
                long double s = 0.0L;
                for (int t = 0; t < 5; ++t) s += A[t][i] * A[t][j];
                ATA[i][j] = s;
            }
            long double s = 0.0L;
            for (int t = 0; t < 5; ++t) s += A[t][i] * b[t];
            ATb[i] = s;
        }
        if (!solveLinear(ATA, ATb, p)) return 1e100L;
        long double res = 0.0L;
        for (int n = 8; n <= 12; ++n) {
            long double pred = p[0] + p[1] * std::pow(rs[0], n) + p[2] * std::pow(rs[1], n);
            res = std::max(res, std::fabs(pred - ld[n]));
        }
        return res;
    };

    std::array<long double, 2> rs{0.137L, 0.045L};
    std::vector<long double> p;
    long double best = fitResidual(rs, p);
    long double step = 0.005L;
    for (int iter = 0; iter < 500; ++iter) {
        bool improved = false;
        for (int idx = 0; idx < 2; ++idx) {
            for (int sgn = -1; sgn <= 1; sgn += 2) {
                std::array<long double, 2> nr = rs;
                nr[idx] += sgn * step;
                if (nr[0] < 0.0L || nr[1] < 0.0L || nr[0] > 0.5L || nr[1] > 0.5L) continue;
                std::vector<long double> p2;
                long double res = fitResidual(nr, p2);
                if (res < best) {
                    best = res;
                    rs = nr;
                    p = p2;
                    improved = true;
                }
            }
        }
        if (!improved) step /= 2.0L;
        if (step < 1e-13L) break;
    }
    long double limit = p.empty() ? ld[12] : p[0];

    long double q = (deltas[12] - deltas[11]) / (deltas[11] - deltas[10]);
    long double deltaLimit = deltas[12] + (deltas[12] - deltas[11]) * q / (1.0L - q);

    {
        std::ofstream out("steps.csv");
        out << "n,a,delta\n";
        for (int n = 1; n <= 10; ++n) {
            out << n << ',' << decimal30(avals[n]) << ',';
            if (n <= 2) out << 0;
            else out << std::fixed << std::setprecision(15) << (double)deltas[n];
            out << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << std::fixed << std::setprecision(12);
        out << "{\"delta\": " << (double)deltaLimit << ", \"limit\": " << (double)limit << "}\n";
    }
    return 0;
}
