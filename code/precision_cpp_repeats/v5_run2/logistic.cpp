// logistic.cpp -- logistic map x(n+1) = 4*x*(1-x), x(0) = 0.1
// Modes:  ./logistic_bench ref    -> reference.csv   (2048-bit, 400 steps)
//         ./logistic_bench acc    -> errors.csv, accuracy.csv (53/128/256-bit vs reference)
//         ./logistic_bench speed  -> speed.csv       (adaptive N, best of 3 timed runs)
// Build:  g++ -O2 -Wall -Wextra -o logistic_bench logistic.cpp -lmpfr
#include <mpfr.h>

#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static const char   *X0_STR  = "0.1";   // x(0) always parsed from this string
static const double  BAD_TOL = 1e-6;    // threshold for "first bad step"
static const long    STEPS   = 400;

// Fixed-decimal string with exactly 60 significant digits.
// mpfr_get_str / mpf_get_str: "the generated string is a fraction, with an
// implicit radix point immediately to the left of the first digit" (MPFR 4.2.2
// manual, Conversion-Functions), i.e. value = 0.digits * 10^exp.
static std::string to_fixed_60(const mpfr_t x) {
    char buf[512];
    mpfr_exp_t exp = 0;
    mpfr_get_str(buf, &exp, 10, 60, x, MPFR_RNDN);  // returns buf itself
    std::string digits(buf, std::strlen(buf));
    if (digits.empty()) return "0";
    std::string out;
    if (exp > 0) {
        size_t e = static_cast<size_t>(exp);
        out.append(digits, 0, e);
        out += '.';
        out.append(digits, e);
    } else {
        out = "0.";
        out.append(static_cast<size_t>(-exp), '0');
        out += digits;
    }
    return out;
}

// One map step, identical operation order in every run (reference included):
//   t = 1 - x ;  x = x * t ;  x = 4 * x      all round-to-nearest.
// (multiplication by 4 is exact, so exactly two rounded operations per step)
static inline void step_mpfr(mpfr_t x, mpfr_t t, const mpfr_t one) {
    mpfr_sub(t, one, x, MPFR_RNDN);
    mpfr_mul(x, x, t, MPFR_RNDN);
    mpfr_mul_ui(x, x, 4, MPFR_RNDN);
}

// ---------------------------------------------------------------- reference
static int mode_ref() {
    mpfr_t x, t, one;
    mpfr_init(x); mpfr_init(t); mpfr_init(one);
    mpfr_set_prec(x, 2048); mpfr_set_prec(t, 2048);
    mpfr_set_ui(one, 1, MPFR_RNDN);
    mpfr_set_str(x, X0_STR, 10, MPFR_RNDN);          // from the STRING "0.1"
    if (mpfr_get_prec(x) != 2048) {
        std::fprintf(stderr, "precision changed by set_str: %lu\n",
                     (unsigned long)mpfr_get_prec(x));
        return 1;
    }
    FILE *f = std::fopen("reference.csv", "w");
    if (!f) { std::perror("reference.csv"); return 1; }
    std::fprintf(f, "step,x\n");
    std::fprintf(f, "0,%s\n", to_fixed_60(x).c_str());
    for (long n = 1; n <= STEPS; ++n) {
        step_mpfr(x, t, one);
        std::fprintf(f, "%ld,%s\n", n, to_fixed_60(x).c_str());
    }
    std::fclose(f);
    mpfr_clear(x); mpfr_clear(t); mpfr_clear(one);
    std::printf("reference.csv written (%ld steps at 2048 bits)\n", STEPS);
    return 0;
}

// --------------------------------------------------------------- accuracy
// The reference trajectory is kept in memory at full 2048-bit precision and the
// error |x_run(n) - x_ref(n)| is computed in a 2048-bit MPFR scratch variable,
// so log10_abs_err is the TRUE error of the run at its own precision (not the
// error of its double-rounded value). Threshold test uses mpfr_cmpabs against
// an exact MPFR tolerance (MPFR comparisons are exact).
static int mode_acc() {
    const mpfr_prec_t REFP = 2048;
    mpfr_t refx, reft, refone;    // reference trajectory (2048 bits)
    mpfr_t runx, runt, runone;    // current run trajectory
    mpfr_t e, tol;                // error scratch (2048 bits), tolerance
    mpfr_init(refx); mpfr_init(reft); mpfr_init(refone);
    mpfr_init(runx); mpfr_init(runt); mpfr_init(runone);
    mpfr_init(e); mpfr_init(tol);
    mpfr_set_prec(refx, REFP); mpfr_set_prec(reft, REFP);
    mpfr_set_prec(runx, REFP); mpfr_set_prec(runt, REFP);
    mpfr_set_prec(e, REFP);
    mpfr_set_ui(refone, 1, MPFR_RNDN);
    mpfr_set_ui(runone, 1, MPFR_RNDN);
    mpfr_set_str(refx, X0_STR, 10, MPFR_RNDN);          // reference from STRING "0.1"
    mpfr_set_d(tol, BAD_TOL, MPFR_RNDN);

    FILE *ef = std::fopen("errors.csv", "w");
    FILE *af = std::fopen("accuracy.csv", "w");
    if (!ef || !af) { std::perror("output"); return 1; }
    std::fprintf(ef, "language,bits,step,log10_abs_err\n");
    std::fprintf(af, "language,bits,first_bad_step\n");

    for (int kind = 0; kind < 3; ++kind) {
        const bool is_double = (kind == 0);
        const long bits = is_double ? 53 : (kind == 1) ? 128 : 256;
        // reset the reference to x(0) = 0.1 for every run
        mpfr_set_str(refx, X0_STR, 10, MPFR_RNDN);
        double xd = 0.0;
        if (is_double) {
            xd = std::strtod(X0_STR, nullptr);          // correctly rounded double of "0.1"
        } else {
            mpfr_set_prec(runx, static_cast<mpfr_prec_t>(bits));
            mpfr_set_prec(runt, static_cast<mpfr_prec_t>(bits));
            mpfr_set_str(runx, X0_STR, 10, MPFR_RNDN);  // from the STRING "0.1"
            if (mpfr_get_prec(runx) != static_cast<mpfr_prec_t>(bits)) {
                std::fprintf(stderr, "precision changed by set_str: %lu (wanted %ld)\n",
                             (unsigned long)mpfr_get_prec(runx), bits);
                return 1;
            }
        }

        long first_bad = -1;
        // step 0 (no map step yet)
        if (is_double) {
            mpfr_set_d(e, xd, MPFR_RNDN);
            mpfr_sub(e, e, refx, MPFR_RNDN);
        } else {
            mpfr_sub(e, runx, refx, MPFR_RNDN);
        }
        {
            double ad = std::fabs(mpfr_get_d(e, MPFR_RNDN));
            double lg = (ad > 0.0) ? std::log10(ad) : -999.0;  // -999 = exact hit
            std::fprintf(ef, "C++,%ld,0,%.10g\n", bits, lg);
        }
        for (long n = 1; n <= STEPS; ++n) {
            step_mpfr(refx, reft, refone);
            if (is_double) {
                double t = 1.0 - xd;
                xd = xd * t;
                xd = 4.0 * xd;
                mpfr_set_d(e, xd, MPFR_RNDN);
                mpfr_sub(e, e, refx, MPFR_RNDN);
            } else {
                step_mpfr(runx, runt, runone);
                mpfr_sub(e, runx, refx, MPFR_RNDN);
            }
            double ad = std::fabs(mpfr_get_d(e, MPFR_RNDN));
            double lg = (ad > 0.0) ? std::log10(ad) : -999.0;
            std::fprintf(ef, "C++,%ld,%ld,%.10g\n", bits, n, lg);
            if (first_bad < 0 && mpfr_cmpabs(e, tol) > 0) first_bad = n;
        }
        std::fprintf(af, "C++,%ld,%ld\n", bits, first_bad);
        std::printf("bits=%3ld  first_bad_step=%ld\n", bits, first_bad);
    }
    std::fclose(ef); std::fclose(af);
    mpfr_clear(refx); mpfr_clear(reft); mpfr_clear(refone);
    mpfr_clear(runx); mpfr_clear(runt); mpfr_clear(runone);
    mpfr_clear(e); mpfr_clear(tol);
    return 0;
}

// ------------------------------------------------------------------ speed
static double bench_double(long N) {
    double x = std::strtod(X0_STR, nullptr);
    auto t0 = std::chrono::steady_clock::now();
    for (long n = 0; n < N; ++n) {
        double t = 1.0 - x;
        x = x * t;
        x = 4.0 * x;
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  final x = %.17g\n", x);   // use the result: loop cannot be optimized away
    return secs;
}

static double bench_mpfr(long N, mpfr_prec_t prec) {
    mpfr_t x, t, one;
    mpfr_init(x); mpfr_init(t); mpfr_init(one);   // allocate ONCE, reuse in the loop
    mpfr_set_prec(x, prec); mpfr_set_prec(t, prec);
    mpfr_set_ui(one, 1, MPFR_RNDN);
    mpfr_set_str(x, X0_STR, 10, MPFR_RNDN);
    auto t0 = std::chrono::steady_clock::now();
    for (long n = 0; n < N; ++n) step_mpfr(x, t, one);
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double xd = mpfr_get_d(x, MPFR_RNDN);
    std::printf("  final x = %.17g\n", xd);
    mpfr_clear(x); mpfr_clear(t); mpfr_clear(one);
    return secs;
}

static int mode_speed() {
    const double TARGET_S = 5.0;        // aim for ~5 s per timed run (allowed: 1..30 s)
    const long   PROBE_N  = 1000000;    // start from N = 1e6, then scale
    const long   MIN_N    = 1000000;
    const long   MAX_N    = 4000000000;
    const int    REPS     = 3;          // repeat 3 times, report the best

    FILE *sf = std::fopen("speed.csv", "w");
    if (!sf) { std::perror("speed.csv"); return 1; }
    std::fprintf(sf, "language,bits,N,seconds,ns_per_step\n");

    for (int kind = 0; kind < 3; ++kind) {           // 0=double, 1=128 bits, 2=256 bits
        long bits = (kind == 0) ? 53 : (kind == 1) ? 128 : 256;
        // probe run to estimate cost per step
        double probe = (kind == 0) ? bench_double(PROBE_N) : bench_mpfr(PROBE_N, bits);
        double ns_per_step = probe * 1e9 / static_cast<double>(PROBE_N);
        long N = static_cast<long>(TARGET_S * 1e9 / ns_per_step);
        if (N < MIN_N) N = MIN_N;
        if (N > MAX_N) N = MAX_N;
        std::printf("bits=%3ld  probe %.2e ns/step -> N = %ld steps\n", bits, ns_per_step, N);

        double best = 1e30;
        for (int rep = 0; rep < REPS; ++rep) {
            double s = (kind == 0) ? bench_double(N) : bench_mpfr(N, bits);
            std::printf("  rep %d: %.4f s (%.2f ns/step)\n", rep + 1, s, s * 1e9 / N);
            if (s < best) best = s;
        }
        std::fprintf(sf, "C++,%ld,%ld,%.6f,%.4f\n", bits, N, best, best * 1e9 / static_cast<double>(N));
        std::printf("bits=%3ld  BEST %.4f s over %ld steps = %.2f ns/step\n",
                    bits, best, N, best * 1e9 / static_cast<double>(N));
    }
    std::fclose(sf);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s ref|acc|speed\n", argv[0]); return 2; }
    std::string mode = argv[1];
    if (mode == "ref")   return mode_ref();
    if (mode == "acc")   return mode_acc();
    if (mode == "speed") return mode_speed();
    std::fprintf(stderr, "unknown mode '%s'\n", mode.c_str());
    return 2;
}
