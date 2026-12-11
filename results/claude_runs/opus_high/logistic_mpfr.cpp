// Logistic map x(n+1) = 4 x(n) (1 - x(n)), x(0) = 0.1, accuracy + speed benchmark.
// C++17 + MPFR (C API; mpreal.h is not installed). Round-to-nearest (MPFR_RNDN) everywhere.
//
// Writes (one header line each, language = "C++"):
//   reference.csv : step,x                       (2048-bit reference, 60 significant digits)
//   errors.csv    : language,bits,step,log10_abs_err
//   accuracy.csv  : language,bits,first_bad_step
//   speed.csv     : language,bits,N,seconds,ns_per_step
//
// Step numbering: step 0 is x(0); steps 0..400 are written (401 rows per run).
// Per-step MPFR operations (same order for every precision):
//   t = 1 - x  (mpfr_ui_sub),  t = x * t  (mpfr_mul),  x = t * 2^2  (mpfr_mul_2ui, exact)
// The double version uses 4.0 * x * (1.0 - x); multiplying by 4 is exact in binary,
// so both forms round the same way.

#include <mpfr.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr int kSteps = 400;
constexpr mpfr_prec_t kRefBits = 2048;
constexpr mpfr_rnd_t RND = MPFR_RNDN;
const double kThreshold = 1e-6;

// mpfr_t is a C array type, which std::vector cannot hold portably; store the structs instead.
class MpVec {
  public:
    explicit MpVec(size_t n) : v_(n) {}
    mpfr_ptr operator[](size_t i) { return &v_[i]; }
    mpfr_srcptr operator[](size_t i) const { return &v_[i]; }
    size_t size() const { return v_.size(); }
  private:
    std::vector<__mpfr_struct> v_;
};

// Value as a decimal string with 60 significant digits (1 digit + 59 after the point).
std::string to_str60(mpfr_srcptr v) {
    char buf[128];
    mpfr_snprintf(buf, sizeof buf, "%.59RNe", v);
    return std::string(buf);
}

// Full trajectory x(0..kSteps) at precision `bits`, stored in variables of that precision.
MpVec trajectory_mpfr(mpfr_prec_t bits) {
    MpVec xs(kSteps + 1);
    for (size_t i = 0; i < xs.size(); ++i) mpfr_init2(xs[i], bits);
    mpfr_t t;
    mpfr_init2(t, bits);
    if (mpfr_set_str(xs[0], "0.1", 10, RND) != 0) {
        std::cerr << "mpfr_set_str failed\n";
        std::exit(1);
    }
    for (int n = 0; n < kSteps; ++n) {
        mpfr_ui_sub(t, 1, xs[n], RND);
        mpfr_mul(t, xs[n], t, RND);
        mpfr_mul_2ui(xs[n + 1], t, 2, RND);
    }
    mpfr_clear(t);
    return xs;
}

void clear_all(MpVec &xs) {
    for (size_t i = 0; i < xs.size(); ++i) mpfr_clear(xs[i]);
}

std::vector<double> trajectory_double() {
    std::vector<double> xs(kSteps + 1);
    xs[0] = 0.1;  // nearest double to 0.1, same as mpfr_set_str("0.1") at 53 bits
    for (int n = 0; n < kSteps; ++n) xs[n + 1] = 4.0 * xs[n] * (1.0 - xs[n]);
    return xs;
}

// Error of a run against the reference. `run` holds values converted exactly to kRefBits.
// Returns first_bad_step (-1 if none) and appends rows to errors.csv.
int write_errors(std::ofstream &err_csv, int bits, const MpVec &run,
                 const MpVec &ref) {
    mpfr_t d, lg;
    mpfr_init2(d, kRefBits);
    mpfr_init2(lg, 64);
    int first_bad = -1;
    for (int n = 0; n <= kSteps; ++n) {
        mpfr_sub(d, run[n], ref[n], RND);
        mpfr_abs(d, d, RND);
        if (first_bad < 0 && mpfr_cmp_d(d, kThreshold) > 0) first_bad = n;
        mpfr_log10(lg, d, RND);  // -Inf if the error is exactly 0
        double l = mpfr_get_d(lg, RND);
        char buf[64];
        if (std::isinf(l)) std::snprintf(buf, sizeof buf, "-Inf");
        else std::snprintf(buf, sizeof buf, "%.6f", l);
        err_csv << "C++," << bits << ',' << n << ',' << buf << '\n';
    }
    mpfr_clear(d);
    mpfr_clear(lg);
    return first_bad;
}

// Copy values of any precision into kRefBits variables (exact, since kRefBits >= source bits).
MpVec widen(const MpVec &src) {
    MpVec out(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        mpfr_init2(out[i], kRefBits);
        mpfr_set(out[i], src[i], RND);
    }
    return out;
}

MpVec widen(const std::vector<double> &src) {
    MpVec out(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        mpfr_init2(out[i], kRefBits);
        mpfr_set_d(out[i], src[i], RND);
    }
    return out;
}

// ---------------- speed ----------------
using Clock = std::chrono::steady_clock;

// Returns elapsed seconds; final x in *out so the loop cannot be optimised away.
double time_double(long long N, double *out) {
    double x = 0.1;
    auto t0 = Clock::now();
    for (long long i = 0; i < N; ++i) x = 4.0 * x * (1.0 - x);
    auto t1 = Clock::now();
    *out = x;
    return std::chrono::duration<double>(t1 - t0).count();
}

double time_mpfr(mpfr_prec_t bits, long long N, double *out) {
    mpfr_t x, t;  // allocated once, reused in the loop
    mpfr_init2(x, bits);
    mpfr_init2(t, bits);
    mpfr_set_str(x, "0.1", 10, RND);
    auto t0 = Clock::now();
    for (long long i = 0; i < N; ++i) {
        mpfr_ui_sub(t, 1, x, RND);
        mpfr_mul(t, x, t, RND);
        mpfr_mul_2ui(x, t, 2, RND);
    }
    auto t1 = Clock::now();
    *out = mpfr_get_d(x, RND);
    mpfr_clear(x);
    mpfr_clear(t);
    return std::chrono::duration<double>(t1 - t0).count();
}

double time_any(int bits, long long N, double *out) {
    return bits == 53 ? time_double(N, out) : time_mpfr(bits, N, out);
}

}  // namespace

int main() {
    // ---- 1. Reference at 2048 bits ----
    MpVec ref = trajectory_mpfr(kRefBits);
    {
        std::ofstream f("reference.csv");
        f << "step,x\n";
        for (int n = 0; n <= kSteps; ++n) f << n << ',' << to_str60(ref[n]) << '\n';
    }

    // Check A: reference vs a 4096-bit run (60-digit strings must agree at every step).
    {
        MpVec ref2 = trajectory_mpfr(4096);
        mpfr_t d;
        mpfr_init2(d, 4096);
        int mismatches = 0;
        double maxlog = -1e300;
        for (int n = 0; n <= kSteps; ++n) {
            if (to_str60(ref[n]) != to_str60(ref2[n])) ++mismatches;
            mpfr_sub(d, ref[n], ref2[n], RND);
            mpfr_abs(d, d, RND);
            if (!mpfr_zero_p(d)) {
                mpfr_log10(d, d, RND);
                maxlog = std::max(maxlog, mpfr_get_d(d, RND));
            }
        }
        std::printf("Check A: 2048-bit vs 4096-bit reference: 60-digit mismatches = %d, "
                    "max log10|diff| = %.1f\n", mismatches, maxlog);
        mpfr_clear(d);
        clear_all(ref2);
    }

    // ---- 2. Accuracy runs ----
    std::ofstream err_csv("errors.csv");
    err_csv << "language,bits,step,log10_abs_err\n";
    std::ofstream acc_csv("accuracy.csv");
    acc_csv << "language,bits,first_bad_step\n";

    std::vector<double> xd = trajectory_double();

    // Check B: MPFR at 53 bits must reproduce the double trajectory bit for bit.
    {
        MpVec x53 = trajectory_mpfr(53);
        int diff = 0;
        for (int n = 0; n <= kSteps; ++n)
            if (mpfr_get_d(x53[n], RND) != xd[n]) ++diff;
        std::printf("Check B: double vs MPFR-53 trajectory: %d differing steps of %d\n",
                    diff, kSteps + 1);
        clear_all(x53);
    }

    {
        MpVec w = widen(xd);
        int fb = write_errors(err_csv, 53, w, ref);
        acc_csv << "C++,53," << fb << '\n';
        std::printf("bits=%4d (double): first step with |err| > 1e-6: %d\n", 53, fb);
        clear_all(w);
    }
    for (int bits : {128, 256}) {
        MpVec xs = trajectory_mpfr(bits);
        MpVec w = widen(xs);
        int fb = write_errors(err_csv, bits, w, ref);
        acc_csv << "C++," << bits << ',' << fb << '\n';
        std::printf("bits=%4d (MPFR)  : first step with |err| > 1e-6: %d   x(0)=%s\n", bits, fb,
                    to_str60(xs[0]).substr(0, 45).c_str());
        clear_all(w);
        clear_all(xs);
    }
    clear_all(ref);

    // ---- 3. Speed ----
    std::ofstream sp_csv("speed.csv");
    sp_csv << "language,bits,N,seconds,ns_per_step\n";
    const double kTarget = 3.0;  // aim for ~3 s per timed run (allowed window 1..30 s)
    for (int bits : {53, 128, 256}) {
        long long N = 1000000;
        double out = 0;
        double t = time_any(bits, N, &out);
        while (t < 1.0) {  // scale N up until a run takes >= 1 s
            double factor = (t > 0.01) ? kTarget / t : 10.0;
            N = static_cast<long long>(static_cast<double>(N) * factor);
            t = time_any(bits, N, &out);
        }
        // 3 timed repeats at the final N, keep the fastest (least disturbed by other jobs).
        double best = t;
        for (int r = 0; r < 3; ++r) best = std::min(best, time_any(bits, N, &out));
        double ns = best * 1e9 / static_cast<double>(N);
        std::printf("speed bits=%4d: N=%lld  best of 4 = %.3f s  -> %.2f ns/step (final x=%.6f)\n",
                    bits, N, best, ns, out);
        char line[160];
        std::snprintf(line, sizeof line, "C++,%d,%lld,%.6f,%.4f\n", bits, N, best, ns);
        sp_csv << line;
    }
    return 0;
}
