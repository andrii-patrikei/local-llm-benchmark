// mpfr_bench.cpp -- logistic map x(n+1) = 4*x(n)*(1-x(n)), x(0) = 0.1
//
// Modes:
//   ref    : 2048-bit MPFR reference orbit (steps 0..399)  -> reference.csv
//   acc    : double (53-bit) + MPFR 128/256-bit orbits, errors vs reference
//            -> errors.csv, accuracy.csv
//   speed  : timed runs (double / MPFR 128 / MPFR 256)     -> speed.csv
//   all    : all of the above (default)
//
// Build:  g++ -O2 -Wall -Wextra -o mpfr_bench mpfr_bench.cpp -lmpfr -lgmp
// Run:    ./mpfr_bench [all|ref|acc|speed]
//
// Conventions:
//   * "400 steps" is read as 400 orbit points, steps 0..399.
//   * x(0) = 0.1 is created from the STRING "0.1": mpfr_set_str for MPFR
//     runs, strtod("0.1") for the double run (nearest double to the string).
//   * Every MPFR operation rounds with MPFR_RNDN.
//   * Errors are |x(n) - reference(n)| computed at 2048 bits.
//   * Orbits are walked in lockstep (reference recomputed per run); no MPFR
//     variables are allocated inside any timed loop.
//
// MPFR API checked against /usr/share/doc/libmpfr-doc/mpfr.html (MPFR 4.2.2):
//   mpfr_set_str, mpfr_init2, mpfr_set_ui, mpfr_set_d, mpfr_sub, mpfr_mul,
//   mpfr_get_d, mpfr_clears, mpfr_fprintf ('R' type: the conversion applies to
//   a mpfr_t argument; for 'g' the precision is the number of significant
//   digits). Note from the manual: <stdio.h> must be included BEFORE mpfr.h
//   for the mpfr_fprintf prototypes. (mpfr_printf writes to stdout, so the
//   reference CSV uses mpfr_fprintf with an explicit FILE*.)

#include <cstdio>   // must precede mpfr.h (mpfr_printf prototypes)
#include <mpfr.h>

#include <cmath>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

constexpr int       kRefBits    = 2048;   // reference precision
constexpr int       kPoints     = 400;    // orbit points: steps 0..399
constexpr double    kTol        = 1e-6;   // "bad" threshold
constexpr long long kStartN     = 1000000;      // timing starts at N = 1e6
constexpr long long kNMin       = 100000;
constexpr long long kNMax       = 4000000000LL;
constexpr double    kTargetSecs = 3.0;    // aim for ~3 s per timed run

void open_or_fail(FILE** f, const char* path)
{
    *f = std::fopen(path, "wb");
    if (*f == nullptr) {
        std::perror(path);
        std::exit(1);
    }
}

// x <- 4*x*(1-x) in place; one, four, tmp preallocated by the caller.
void step_map(mpfr_ptr x, mpfr_ptr one, mpfr_ptr four, mpfr_ptr tmp)
{
    mpfr_sub(tmp, one, x, MPFR_RNDN);        // tmp = 1 - x
    mpfr_mul(x, four, x, MPFR_RNDN);         // x = 4*x
    mpfr_mul(x, x, tmp, MPFR_RNDN);          // x = 4*x*(1-x)
}

// Allocate + init the constants and scratch used by step_map.
void init_helpers(mpfr_ptr one, mpfr_ptr four, mpfr_ptr tmp, int bits)
{
    mpfr_init2(one,  64);                    // 1 and 4 are exact at prec >= 2
    mpfr_init2(four, 64);
    mpfr_init2(tmp,  bits);
    mpfr_set_ui(one,  1, MPFR_RNDN);
    mpfr_set_ui(four, 4, MPFR_RNDN);
}

void set_x0_or_fail(mpfr_ptr x)
{
    if (mpfr_set_str(x, "0.1", 10, MPFR_RNDN) != 0) {
        std::fprintf(stderr, "mpfr_set_str(\"0.1\") failed\n");
        std::exit(1);
    }
}

void write_reference_csv(const char* path)
{
    FILE* f = nullptr;
    open_or_fail(&f, path);
    std::fprintf(f, "step,x\n");
    mpfr_t x, one, four, tmp;   // mpfr_t is an array type: storage on the stack
    mpfr_init2(x, kRefBits);
    init_helpers(one, four, tmp, kRefBits);
    set_x0_or_fail(x);
    for (int n = 0; n < kPoints; ++n) {
        std::fprintf(f, "%d,", n);
        mpfr_fprintf(f, "%.60Rg\n", x);      // up to 60 significant digits
        if (n + 1 < kPoints) step_map(x, one, four, tmp);
    }
    std::fclose(f);
    mpfr_clears(x, one, four, tmp, nullptr);
    std::printf("reference.csv written: %d steps at %d bits\n", kPoints, kRefBits);
}

double log10_or_sentinel(double e)
{
    // log10(0) = -inf; the sentinel keeps the CSV numeric. In practice the
    // error is never exactly 0 (the zero-error counter is printed below).
    if (e > 0.0) return std::log10(e);
    return -320.0;
}

// Double (53-bit) run: walk the double orbit in lockstep with the 2048-bit
// reference; the error is computed at 2048 bits.
void accuracy_double(FILE* ferr, FILE* facc)
{
    mpfr_t rx, xd, e, one, four, tmp;
    mpfr_init2(rx, kRefBits);
    mpfr_init2(xd, kRefBits);
    mpfr_init2(e,  kRefBits);
    init_helpers(one, four, tmp, kRefBits);
    set_x0_or_fail(rx);
    double x = std::strtod("0.1", nullptr);  // nearest double to "0.1"
    int first_bad = -1, zeros = 0;
    for (int n = 0; n < kPoints; ++n) {
        mpfr_set_d(xd, x, MPFR_RNDN);        // exact: 53-bit double -> 2048-bit
        mpfr_sub(e, rx, xd, MPFR_RNDN);
        if (mpfr_sgn(e) == 0) ++zeros;
        double ed = std::fabs(mpfr_get_d(e, MPFR_RNDN));
        std::fprintf(ferr, "C++,53,%d,%.12g\n", n, log10_or_sentinel(ed));
        if (first_bad < 0 && ed > kTol) first_bad = n;
        if (n + 1 < kPoints) {
            step_map(rx, one, four, tmp);
            x = 4.0 * x * (1.0 - x);
        }
    }
    std::fprintf(facc, "C++,53,%d\n", first_bad);
    std::printf("C++ double (53 bits): first_bad_step = %d  (zero errors: %d)\n",
                first_bad, zeros);
    mpfr_clears(rx, xd, e, one, four, tmp, nullptr);
}

// MPFR run at `bits`: same lockstep scheme, x(0) from the string "0.1".
void accuracy_mpfr(int bits, FILE* ferr, FILE* facc)
{
    mpfr_t rx, x, e, one, four, tmp;
    mpfr_init2(rx, kRefBits);
    mpfr_init2(x,  bits);
    mpfr_init2(e,  kRefBits);
    init_helpers(one, four, tmp, kRefBits);
    set_x0_or_fail(rx);
    set_x0_or_fail(x);
    int first_bad = -1, zeros = 0;
    for (int n = 0; n < kPoints; ++n) {
        mpfr_sub(e, rx, x, MPFR_RNDN);       // difference at 2048 bits
        if (mpfr_sgn(e) == 0) ++zeros;
        double ed = std::fabs(mpfr_get_d(e, MPFR_RNDN));
        std::fprintf(ferr, "C++,%d,%d,%.12g\n", bits, n, log10_or_sentinel(ed));
        if (first_bad < 0 && ed > kTol) first_bad = n;
        if (n + 1 < kPoints) {
            step_map(rx, one, four, tmp);
            step_map(x,  one, four, tmp);
        }
    }
    std::fprintf(facc, "C++,%d,%d\n", bits, first_bad);
    std::printf("C++ MPFR (%d bits): first_bad_step = %d  (zero errors: %d)\n",
                bits, first_bad, zeros);
    mpfr_clears(rx, x, e, one, four, tmp, nullptr);
}

void accuracy_phase()
{
    FILE* ferr = nullptr;
    FILE* facc = nullptr;
    open_or_fail(&ferr, "errors.csv");
    open_or_fail(&facc, "accuracy.csv");
    std::fprintf(ferr, "language,bits,step,log10_abs_err\n");
    std::fprintf(facc, "language,bits,first_bad_step\n");
    accuracy_double(ferr, facc);
    accuracy_mpfr(128, ferr, facc);
    accuracy_mpfr(256, ferr, facc);
    std::fclose(ferr);
    std::fclose(facc);
}

// ---- timing ----

double time_double(long long N, double& sink)
{
    double x = std::strtod("0.1", nullptr);
    auto t0 = std::chrono::steady_clock::now();
    for (long long n = 0; n < N; ++n) x = 4.0 * x * (1.0 - x);
    auto t1 = std::chrono::steady_clock::now();
    sink = x;   // keep the loop alive
    return std::chrono::duration<double>(t1 - t0).count();
}

double time_mpfr(int bits, long long N, double& sink)
{
    mpfr_t x, one, four, tmp;               // allocated once, reused in the loop
    mpfr_init2(x, bits);
    init_helpers(one, four, tmp, bits);
    set_x0_or_fail(x);
    auto t0 = std::chrono::steady_clock::now();
    for (long long n = 0; n < N; ++n) step_map(x, one, four, tmp);
    auto t1 = std::chrono::steady_clock::now();
    sink = mpfr_get_d(x, MPFR_RNDN);
    mpfr_clears(x, one, four, tmp, nullptr);
    return std::chrono::duration<double>(t1 - t0).count();
}

// Start at N = 1e6 (task), scale until the timed run takes 1..30 s, report it.
void speed_phase()
{
    FILE* fs = nullptr;
    open_or_fail(&fs, "speed.csv");
    std::fprintf(fs, "language,bits,N,seconds,ns_per_step\n");
    const int bits_list[] = {53, 128, 256};
    for (int bits : bits_list) {
        long long N = kStartN;
        for (int attempt = 0; attempt < 8; ++attempt) {
            double secs = 0.0, sink = 0.0;
            if (bits == 53) secs = time_double(N, sink);
            else            secs = time_mpfr(bits, N, sink);
            if (secs >= 1.0 && secs <= 30.0) {
                double ns = secs * 1e9 / static_cast<double>(N);
                std::fprintf(fs, "C++,%d,%lld,%.6f,%.4f\n", bits, N, secs, ns);
                std::printf("speed: bits=%3d  N=%11lld  %.3f s  %.2f ns/step  (final x=%.6f)\n",
                            bits, N, secs, ns, sink);
                break;
            }
            long long NN = static_cast<long long>(std::llround(
                static_cast<double>(N) * (kTargetSecs / secs)));
            if (NN < kNMin) NN = kNMin;
            if (NN > kNMax) NN = kNMax;
            N = NN;
        }
    }
    std::fclose(fs);
}

} // namespace

int main(int argc, char** argv)
{
    std::string mode = (argc > 1) ? argv[1] : "all";
    std::printf("MPFR version: %s\n", mpfr_get_version());
    if (mode == "ref" || mode == "all")   write_reference_csv("reference.csv");
    if (mode == "acc" || mode == "all")   accuracy_phase();
    if (mode == "speed" || mode == "all") speed_phase();
    if (mode != "ref" && mode != "acc" && mode != "speed" && mode != "all") {
        std::fprintf(stderr, "usage: %s [all|ref|acc|speed]\n", argv[0]);
        return 1;
    }
    return 0;
}
