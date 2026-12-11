// logistic.cpp
// Logistic map x(n+1) = 4 x(n) (1 - x(n)), x(0) = 0.1, NSTEPS = 400.
// Parts: 2048-bit MPFR reference, accuracy of double / MPFR-128 / MPFR-256,
// and timing of the map for each precision.
//
// Build: g++ -std=c++17 -O2 -Wall -Wextra -o logistic logistic.cpp -lmpfr -lgmp
// Run:   ulimit -v 3000000 && ./logistic
//
// Reading used: "x(0) = 0.1" means the decimal string "0.1" converted at each
// precision (mpfr_set_str for MPFR, strtod for double). Errors are measured
// against the 2048-bit reference for steps 0..400 (401 rows per run).
// Each step is computed as: t = 1 - x; x = x * t (rounded); x = 4 * x (exact).

#include <mpfr.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static const int NSTEPS = 400;
static const mpfr_prec_t REF_BITS = 2048;

static void die(const char* msg) {
    std::fprintf(stderr, "error: %s\n", msg);
    std::exit(1);
}

// One map step on an MPFR value, in place. t is scratch with the same precision as x.
static void mp_step(mpfr_t x, mpfr_t t) {
    mpfr_ui_sub(t, 1, x, MPFR_RNDN);    // t = 1 - x
    mpfr_mul(x, x, t, MPFR_RNDN);       // x = x * (1 - x)
    mpfr_mul_2ui(x, x, 2, MPFR_RNDN);   // x = 4 * x (exact: power of two)
}

// One map step in double.
static double d_step(double x) {
    double t = 1.0 - x;
    double y = x * t;
    return 4.0 * y;
}

// log10 |x - ref| with the difference computed at REF_BITS. d is REF_BITS scratch,
// l is a small scratch for the log.
static double log10_abs_diff(mpfr_t x, mpfr_t ref, mpfr_t d, mpfr_t l) {
    mpfr_sub(d, x, ref, MPFR_RNDN);
    mpfr_abs(d, d, MPFR_RNDN);
    if (mpfr_zero_p(d)) return -INFINITY;
    mpfr_log10(l, d, MPFR_RNDN);
    return mpfr_get_d(l, MPFR_RNDN);
}

// Reference by plain loop (the "simple version"); there is no faster variant
// needed for 400 steps.
static void build_reference(mpfr_t ref[NSTEPS + 1]) {
    for (int n = 0; n <= NSTEPS; ++n) mpfr_init2(ref[n], REF_BITS);
    mpfr_t t;
    mpfr_init2(t, REF_BITS);
    if (mpfr_set_str(ref[0], "0.1", 10, MPFR_RNDN) == -1) die("set_str ref");
    for (int n = 1; n <= NSTEPS; ++n) {
        mpfr_set(ref[n], ref[n - 1], MPFR_RNDN);
        mp_step(ref[n], t);
    }
    mpfr_clear(t);
}

static void write_reference(mpfr_t ref[NSTEPS + 1]) {
    FILE* f = std::fopen("reference.csv", "w");
    if (!f) die("open reference.csv");
    std::fprintf(f, "step,x\n");
    for (int n = 0; n <= NSTEPS; ++n) {
        mpfr_fprintf(f, "%d,%.59Re\n", n, ref[n]);
    }
    std::fclose(f);
}

// Accuracy of an MPFR run at prec bits. Fills errs[0..NSTEPS].
static void run_mpfr_accuracy(mpfr_prec_t prec, mpfr_t ref[NSTEPS + 1],
                              std::vector<double>& errs) {
    mpfr_t x, t, d, l;
    mpfr_init2(x, prec);
    mpfr_init2(t, prec);
    mpfr_init2(d, REF_BITS);
    mpfr_init2(l, 64);
    if (mpfr_set_str(x, "0.1", 10, MPFR_RNDN) == -1) die("set_str run");
    errs.assign(NSTEPS + 1, 0.0);
    errs[0] = log10_abs_diff(x, ref[0], d, l);
    for (int n = 1; n <= NSTEPS; ++n) {
        mp_step(x, t);
        errs[n] = log10_abs_diff(x, ref[n], d, l);
    }
    mpfr_clear(x);
    mpfr_clear(t);
    mpfr_clear(d);
    mpfr_clear(l);
}

// Accuracy of the double run. Fills errs[0..NSTEPS].
static void run_double_accuracy(mpfr_t ref[NSTEPS + 1], std::vector<double>& errs) {
    mpfr_t x, d, l;
    mpfr_init2(x, REF_BITS);
    mpfr_init2(d, REF_BITS);
    mpfr_init2(l, 64);
    double xd = std::strtod("0.1", nullptr);
    errs.assign(NSTEPS + 1, 0.0);
    mpfr_set_d(x, xd, MPFR_RNDN);  // exact conversion of the double into 2048 bits
    errs[0] = log10_abs_diff(x, ref[0], d, l);
    for (int n = 1; n <= NSTEPS; ++n) {
        xd = d_step(xd);
        mpfr_set_d(x, xd, MPFR_RNDN);
        errs[n] = log10_abs_diff(x, ref[n], d, l);
    }
    mpfr_clear(x);
    mpfr_clear(d);
    mpfr_clear(l);
}

// Timing. Each function runs N steps from x(0) = 0.1 and returns seconds.
// Result is written to a volatile sink so the loop cannot be removed.
static volatile double g_sink = 0.0;

static double time_double(long long N) {
    double x = std::strtod("0.1", nullptr);
    auto t0 = std::chrono::steady_clock::now();
    for (long long i = 0; i < N; ++i) x = d_step(x);
    auto t1 = std::chrono::steady_clock::now();
    g_sink = x;
    return std::chrono::duration<double>(t1 - t0).count();
}

// x and t are initialised once by the caller; only the loop is timed.
static double time_mpfr(long long N, mpfr_t x, mpfr_t t) {
    if (mpfr_set_str(x, "0.1", 10, MPFR_RNDN) == -1) die("set_str time");
    auto t0 = std::chrono::steady_clock::now();
    for (long long i = 0; i < N; ++i) mp_step(x, t);
    auto t1 = std::chrono::steady_clock::now();
    g_sink = mpfr_get_d(x, MPFR_RNDN);
    return std::chrono::duration<double>(t1 - t0).count();
}

// Pick N: start at 1e6 and multiply by 10 until one run takes >= 1 s.
// Then do two more runs at that N and keep the fastest of the three.
struct BenchResult {
    long long N;
    double seconds;
};

template <typename Fn>
static BenchResult bench(Fn run) {
    long long N = 1000000;
    double secs = 0.0;
    for (;;) {
        secs = run(N);
        std::printf("  calibrate N=%lld -> %.4f s\n", N, secs);
        if (secs >= 1.0 || N >= 10000000000LL) break;
        N *= 10;
    }
    for (int r = 0; r < 2; ++r) {
        double s = run(N);
        std::printf("  repeat    N=%lld -> %.4f s\n", N, s);
        if (s < secs) secs = s;
    }
    return {N, secs};
}

int main() {
    // ---- reference ----
    mpfr_t ref[NSTEPS + 1];
    build_reference(ref);
    write_reference(ref);
    mpfr_printf("reference: x(1)=%.10Rg  x(400)=%.10Rg\n", ref[1], ref[NSTEPS]);

    // ---- accuracy ----
    std::vector<double> e_d, e_128, e_256;
    run_double_accuracy(ref, e_d);
    run_mpfr_accuracy(128, ref, e_128);
    run_mpfr_accuracy(256, ref, e_256);

    struct Acc {
        const char* name;
        int bits;
        std::vector<double>* errs;
    };
    Acc runs[3] = {{"double", 53, &e_d}, {"mpfr", 128, &e_128}, {"mpfr", 256, &e_256}};

    FILE* fe = std::fopen("errors.csv", "w");
    FILE* fa = std::fopen("accuracy.csv", "w");
    if (!fe || !fa) die("open errors/accuracy");
    std::fprintf(fe, "language,bits,step,log10_abs_err\n");
    std::fprintf(fa, "language,bits,first_bad_step\n");
    for (const Acc& r : runs) {
        int first_bad = -1;
        for (int n = 0; n <= NSTEPS; ++n) {
            double le = (*r.errs)[n];
            std::fprintf(fe, "C++,%d,%d,%.17g\n", r.bits, n, le);
            if (first_bad < 0 && n >= 1 && le > -6.0) first_bad = n;  // |err| > 1e-6
        }
        std::fprintf(fa, "C++,%d,%d\n", r.bits, first_bad);
        std::printf("accuracy %s %d bits: first step with |err| > 1e-6 = %d, "
                    "log10 err at step 1 = %.3g, at step 400 = %.3g\n",
                    r.name, r.bits, first_bad, (*r.errs)[1], (*r.errs)[NSTEPS]);
    }
    std::fclose(fe);
    std::fclose(fa);

    // ---- speed ----
    FILE* fs = std::fopen("speed.csv", "w");
    if (!fs) die("open speed.csv");
    std::fprintf(fs, "language,bits,N,seconds,ns_per_step\n");

    BenchResult bd = bench([](long long N) { return time_double(N); });
    std::fprintf(fs, "C++,53,%lld,%.6f,%.4f\n", bd.N, bd.seconds,
                 bd.seconds * 1e9 / static_cast<double>(bd.N));
    std::printf("speed double 53 bits: N=%lld best=%.4f s -> %.4f ns/step\n", bd.N,
                bd.seconds, bd.seconds * 1e9 / static_cast<double>(bd.N));

    const mpfr_prec_t speed_bits[2] = {128, 256};
    for (mpfr_prec_t p : speed_bits) {
        mpfr_t x, t;
        mpfr_init2(x, p);
        mpfr_init2(t, p);
        BenchResult b = bench([&](long long N) { return time_mpfr(N, x, t); });
        std::fprintf(fs, "C++,%ld,%lld,%.6f,%.4f\n", static_cast<long>(p), b.N, b.seconds,
                     b.seconds * 1e9 / static_cast<double>(b.N));
        std::printf("speed mpfr %ld bits: N=%lld best=%.4f s -> %.4f ns/step\n",
                    static_cast<long>(p), b.N, b.seconds,
                    b.seconds * 1e9 / static_cast<double>(b.N));
        mpfr_clear(x);
        mpfr_clear(t);
    }
    std::fclose(fs);

    for (int n = 0; n <= NSTEPS; ++n) mpfr_clear(ref[n]);
    std::printf("sink=%g\n", static_cast<double>(g_sink));
    return 0;
}
