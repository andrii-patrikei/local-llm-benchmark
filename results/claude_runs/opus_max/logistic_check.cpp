// logistic_check.cpp
// Independent checks for logistic_bench. Run it after logistic_bench, in the
// same folder. It reads reference.csv / errors.csv / accuracy.csv only as text
// lines and compares them with lines it builds itself (no CSV parsing).
//
//  (A) tiny known example: exact rational orbit (GMP mpq) vs 2048-bit reference
//  (B) closed form x(n) = sin^2(2^n * asin(sqrt(0.1))) at 4096 bits
//      vs reference.csv (all 401 lines, text must match) and vs the 2048-bit orbit
//  (C) MPFR at 53 bits reproduces the double orbit bit for bit
//  (D) fast timing loops give the same bits as the simple loops, every step
//  (E) C++ rows of errors.csv and accuracy.csv recomputed against the closed form
//
// Build: g++ -std=c++17 -O2 -Wall -Wextra -o logistic_check logistic_check.cpp -lmpfr -lgmp

#include "logistic_common.hpp"

#include <gmp.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <string>
#include <vector>

using namespace lm;

namespace {

int g_failures = 0;

void verdict(const char* name, bool ok) {
    std::printf("%s: %s\n\n", name, ok ? "PASS" : "FAIL");
    if (!ok) ++g_failures;
}

// log10 |a - b| through a 4096-bit difference, mpfr_get_d_2exp and std::log10
// (a different path than logistic_bench, which uses mpfr_log10).
// |a - b| = m * 2^e with 0.5 <= m < 1, so tiny values (e.g. 1e-600) do not
// underflow to 0 the way a plain mpfr_get_d would.
double log10_diff(mpfr_srcptr a, mpfr_srcptr b) {
    mpfr_t d;
    mpfr_init2(d, 4096);
    mpfr_sub(d, a, b, RND);
    mpfr_abs(d, d, RND);
    long e = 0;
    const double m = mpfr_get_d_2exp(&e, d, RND);
    mpfr_clear(d);
    if (m == 0.0) return -INFINITY;  // exact zero
    return std::log10(m) + static_cast<double>(e) * std::log10(2.0);
}

std::vector<std::string> read_lines_with_prefix(const char* path, const std::string& prefix) {
    std::vector<std::string> out;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.compare(0, prefix.size(), prefix) == 0) out.push_back(line);
    }
    return out;
}

int count_mismatches(const std::vector<std::string>& expected,
                     const std::vector<std::string>& actual, const char* what) {
    int bad = 0;
    if (expected.size() != actual.size()) {
        std::printf("  %s: %zu lines expected, %zu found\n", what, expected.size(), actual.size());
        return 1;
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (expected[i] != actual[i]) {
            if (bad < 3)
                std::printf("  %s mismatch:\n    expected %s\n    found    %s\n", what,
                            expected[i].c_str(), actual[i].c_str());
            ++bad;
        }
    }
    return bad;
}

}  // namespace

int main() {
    MpfrVec ref(kSteps + 1, kRefBits);
    series_mpfr(ref, kRefBits);

    // ---- (A) exact rational orbit ------------------------------------------------
    {
        std::printf("(A) exact rational orbit (GMP mpq) vs 2048-bit reference\n");
        mpq_t q, one, t;
        mpq_init(q);
        mpq_init(one);
        mpq_init(t);
        mpq_set_ui(q, 1, 10);  // 1/10, already canonical
        mpq_set_ui(one, 1, 1);
        mpfr_t qf;
        mpfr_init2(qf, 8192);
        const int nmax = 12;
        double worst = -INFINITY;
        for (int n = 0; n <= nmax; ++n) {
            mpfr_set_q(qf, q, RND);  // exact x(n) rounded to 8192 bits
            worst = std::max(worst, log10_diff(ref[n], qf));
            if (n <= 4)
                std::printf("  n=%d exact %s\n      ref   %s\n", n, fmt60(qf).c_str(),
                            fmt60(ref[n]).c_str());
            mpq_sub(t, one, q);     // 1 - x
            mpq_mul(q, q, t);       // x (1 - x)
            mpq_mul_2exp(q, q, 2);  // 4 x (1 - x)
        }
        std::printf("  max log10|ref - exact| over n=0..%d: %.1f (expect about -614)\n", nmax,
                    worst);
        mpfr_clear(qf);
        mpq_clear(q);
        mpq_clear(one);
        mpq_clear(t);
        // finite: the differences cannot be exactly 0 (x(n) is not a binary fraction)
        verdict("(A)", std::isfinite(worst) && worst < -600.0);
    }

    // Closed form at 4096 bits: x(n) = sin^2(2^n * theta), theta = asin(sqrt(0.1))
    MpfrVec cf(kSteps + 1, 4096);
    {
        mpfr_t theta, s;
        mpfr_init2(theta, 4096);
        mpfr_init2(s, 4096);
        set_x0(s);
        mpfr_sqrt(s, s, RND);
        mpfr_asin(theta, s, RND);
        for (int n = 0; n <= kSteps; ++n) {
            mpfr_mul_2ui(s, theta, n, RND);  // 2^n * theta, exact
            mpfr_sin(s, s, RND);
            mpfr_sqr(cf[n], s, RND);
        }
        mpfr_clear(theta);
        mpfr_clear(s);
    }

    // ---- (B) closed form vs reference.csv and vs the 2048-bit orbit ---------------
    {
        std::printf("(B) closed form sin^2(2^n asin(sqrt(0.1))) at 4096 bits\n");
        std::vector<std::string> expected;
        expected.push_back("step,x");
        int bad_digits = 0;
        double worst = -INFINITY;
        for (int n = 0; n <= kSteps; ++n) {
            const std::string xs = fmt60(cf[n]);
            int digits = 0;
            for (char ch : xs.substr(0, xs.find('e')))
                if (std::isdigit(static_cast<unsigned char>(ch))) ++digits;
            if (digits != 60) ++bad_digits;
            expected.push_back(std::to_string(n) + "," + xs);
            worst = std::max(worst, log10_diff(cf[n], ref[n]));
        }
        std::vector<std::string> actual = read_lines_with_prefix("reference.csv", "");
        const int mism = count_mismatches(expected, actual, "reference.csv");
        std::printf("  reference.csv: %zu lines read, %d mismatching lines, %d values without 60 digits\n",
                    actual.size(), mism, bad_digits);
        std::printf("  max log10|closed form - 2048-bit orbit| over n=0..400: %.1f\n", worst);
        verdict("(B)", mism == 0 && bad_digits == 0 && std::isfinite(worst) && worst < -400.0);
    }

    // ---- (C) MPFR 53 bits == double ------------------------------------------------
    std::vector<double> xd = series_double(kSteps);
    {
        std::printf("(C) MPFR at 53 bits vs double orbit\n");
        MpfrVec x53(kSteps + 1, 53);
        series_mpfr(x53, 53);
        int diff = 0;
        for (int n = 0; n <= kSteps; ++n)
            if (mpfr_get_d(x53[n], RND) != xd[n]) ++diff;
        const bool x0_ok = (xd[0] == 0.1);
        std::printf("  x0: strtod(\"0.1\") == 0.1 literal: %s; value %.20e\n",
                    x0_ok ? "yes" : "no", xd[0]);
        std::printf("  steps with different bits: %d of %d; double x(400) = %.17g\n", diff,
                    kSteps + 1, xd[kSteps]);
        verdict("(C)", diff == 0 && x0_ok);
    }

    // ---- (D) fast loops == simple loops -------------------------------------------
    {
        std::printf("(D) fast timing loops vs simple loops (every step)\n");
        bool ok = true;
        for (int bits : {128, 256}) {
            MpfrVec xs(kSteps + 1, bits);
            series_mpfr(xs, bits);
            mpfr_t x, t;
            mpfr_init2(x, bits);
            mpfr_init2(t, bits);
            set_x0(x);
            int diff = 0;
            for (int n = 1; n <= kSteps; ++n) {
                run_mpfr_fast(x, t, 1);
                if (!mpfr_equal_p(x, xs[n])) ++diff;
            }
            set_x0(x);
            run_mpfr_fast(x, t, kSteps);  // one call with N = 400
            const bool same400 = mpfr_equal_p(x, xs[kSteps]) != 0;
            std::printf("  MPFR %d bits: %d differing steps, N=400 in one call identical: %s\n",
                        bits, diff, same400 ? "yes" : "no");
            ok = ok && diff == 0 && same400;
            mpfr_clear(x);
            mpfr_clear(t);
        }
        int ddiff = 0;
        for (int n = 0; n <= kSteps; ++n)
            if (run_double_fast(x0_double(), n) != xd[n]) ++ddiff;
        std::printf("  double: %d differing steps\n", ddiff);
        verdict("(D)", ok && ddiff == 0);
    }

    // ---- (E) recompute C++ rows of errors.csv and accuracy.csv --------------------
    {
        std::printf("(E) errors.csv / accuracy.csv C++ rows recomputed vs closed form\n");
        std::vector<std::string> err_exp, acc_exp;
        for (int bits : {53, 128, 256}) {
            MpfrVec xm(kSteps + 1, bits);
            if (bits == 53) {
                for (int n = 0; n <= kSteps; ++n) mpfr_set_d(xm[n], xd[n], RND);
            } else {
                series_mpfr(xm, bits);
            }
            int first_bad = -1;
            for (int n = 0; n <= kSteps; ++n) {
                const double lg = log10_diff(xm[n], cf[n]);
                if (first_bad < 0 && lg > -6.0) first_bad = n;  // |err| > 1e-6
                char buf[96];
                std::snprintf(buf, sizeof buf, "C++,%d,%d,%.6f", bits, n, lg);
                err_exp.push_back(buf);
            }
            acc_exp.push_back("C++," + std::to_string(bits) + "," +
                              (first_bad >= 0 ? std::to_string(first_bad) : "NA"));
            std::printf("  bits=%d first_bad_step=%d\n", bits, first_bad);
        }
        const int m1 = count_mismatches(err_exp, read_lines_with_prefix("errors.csv", "C++,"),
                                        "errors.csv");
        const int m2 = count_mismatches(acc_exp, read_lines_with_prefix("accuracy.csv", "C++,"),
                                        "accuracy.csv");
        std::printf("  errors.csv: %zu C++ rows expected, %d mismatching; accuracy.csv: %d mismatching\n",
                    err_exp.size(), m1, m2);
        verdict("(E)", m1 == 0 && m2 == 0);
    }

    mpfr_free_cache();
    std::printf("%s (%d failed)\n", g_failures == 0 ? "ALL CHECKS PASSED" : "SOME CHECKS FAILED",
                g_failures);
    return g_failures == 0 ? 0 : 1;
}
