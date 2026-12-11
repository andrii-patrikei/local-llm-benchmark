// logistic_common.hpp
// Shared code for the logistic-map precision benchmark (C++17, MPFR 4.x).
//
// Map:  x(n+1) = 4 * x(n) * (1 - x(n)),   x(0) = 0.1
// x(0) is always parsed from the STRING "0.1" at the target precision
// (mpfr_set_str for MPFR, strtod for double). Rounding: MPFR_RNDN everywhere.
//
// Operation order is the same for double and MPFR:
//   t = 1 - x   (rounded)
//   x = x * t   (rounded)
//   x = 4 * x   (exact: multiplying by a power of two only changes the exponent)
// The double expression 4.0*x*(1.0-x) = (4.0*x)*(1.0-x) gives the same bits,
// because 4.0*x is exact in binary floating point.
#pragma once

#include <mpfr.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace lm {

constexpr int kSteps = 400;            // values x(0) .. x(400)
constexpr int kRefBits = 2048;         // reference precision
constexpr mpfr_rnd_t RND = MPFR_RNDN;  // round to nearest, ties to even

// Fixed-size array of mpfr_t, all with the same precision, initialised once.
class MpfrVec {
public:
    MpfrVec(std::size_t n, mpfr_prec_t bits) : items_(n) {
        for (auto& it : items_) mpfr_init2(it.v, bits);
    }
    ~MpfrVec() {
        for (auto& it : items_) mpfr_clear(it.v);
    }
    MpfrVec(const MpfrVec&) = delete;
    MpfrVec& operator=(const MpfrVec&) = delete;
    mpfr_ptr operator[](std::size_t i) { return items_[i].v; }
    mpfr_srcptr operator[](std::size_t i) const { return items_[i].v; }
    std::size_t size() const { return items_.size(); }

private:
    struct Item { mpfr_t v; };
    std::vector<Item> items_;  // never resized after construction
};

// x = 0.1 parsed from a string at x's own precision (never via a double).
inline void set_x0(mpfr_ptr x) {
    if (mpfr_set_str(x, "0.1", 10, RND) != 0) {
        std::fprintf(stderr, "mpfr_set_str(\"0.1\") failed\n");
        std::exit(1);
    }
}

// Correctly rounded double nearest to 0.1 (same value as mpfr_set_str at
// 53 bits; logistic_check verifies this).
inline double x0_double() { return std::strtod("0.1", nullptr); }

// ---- Simple versions: plain loops, keep every value x(0..steps) ----------

// Straightforward version: fresh temporaries in every step.
// Used for the 401 accuracy values and the reference.
inline void series_mpfr(MpfrVec& xs, mpfr_prec_t bits) {
    set_x0(xs[0]);
    for (std::size_t n = 0; n + 1 < xs.size(); ++n) {
        mpfr_t one_minus_x, prod;
        mpfr_init2(one_minus_x, bits);
        mpfr_init2(prod, bits);
        mpfr_ui_sub(one_minus_x, 1, xs[n], RND);  // 1 - x
        mpfr_mul(prod, xs[n], one_minus_x, RND);  // x * (1 - x)
        mpfr_mul_ui(xs[n + 1], prod, 4, RND);     // * 4 (exact)
        mpfr_clear(one_minus_x);
        mpfr_clear(prod);
    }
}

inline std::vector<double> series_double(int steps) {
    std::vector<double> xs(steps + 1);
    xs[0] = x0_double();
    for (int n = 0; n < steps; ++n) xs[n + 1] = 4.0 * xs[n] * (1.0 - xs[n]);
    return xs;
}

// ---- Fast versions used for timing: variables initialised once ----------

// N steps on x in place; t is scratch with the same precision as x.
inline void run_mpfr_fast(mpfr_ptr x, mpfr_ptr t, long long N) {
    for (long long i = 0; i < N; ++i) {
        mpfr_ui_sub(t, 1, x, RND);   // t = 1 - x
        mpfr_mul(x, x, t, RND);      // x = x * t
        mpfr_mul_2ui(x, x, 2, RND);  // x = 4 * x (exponent + 2, exact)
    }
}

inline double run_double_fast(double x, long long N) {
    for (long long i = 0; i < N; ++i) x = 4.0 * x * (1.0 - x);
    return x;
}

// Decimal string with 60 significant digits, e.g. "3.6000...000e-01"
// (1 digit before the point + 59 after it).
inline std::string fmt60(mpfr_srcptr x) {
    char buf[128];
    const int len = mpfr_snprintf(buf, sizeof buf, "%.59Re", x);
    if (len < 0 || len >= static_cast<int>(sizeof buf)) {
        std::fprintf(stderr, "mpfr_snprintf failed\n");
        std::exit(1);
    }
    return std::string(buf);
}

}  // namespace lm
