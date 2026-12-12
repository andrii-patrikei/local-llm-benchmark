// logistic.cpp -- Benchmark of the logistic map x(n+1) = 4*x(n)*(1-x(n)) in C++
// with MPFR: accuracy (vs a 2048-bit reference) and speed.
//
// x(0) is created from the STRING "0.1" at the target precision (mpfr_set_str),
// never from a double. All MPFR roundings are MPFR_RNDN (round to nearest).
//
// Outputs (one header line each, append-friendly):
//   reference.csv : step,x          (x = 60 significant decimal digits)
//   errors.csv    : language,bits,step,log10_abs_err
//   accuracy.csv  : language,bits,first_bad_step
//   speed.csv     : language,bits,N,seconds,ns_per_step
//
// Build: g++ -O2 -Wall -Wextra logistic.cpp -o logistic -lmpfr

#include <stdio.h>    // must precede <mpfr.h> (MPFR manual 4.2.2, section 5.9.1)
#include <mpfr.h>
#include <stdlib.h>
#include <string>
#include <vector>
#include <chrono>

// One iteration of the map, MPFR, round-to-nearest everywhere.
// Operation order matches the double expression 4.0*x*(1.0-x):
// 4*x first (exact: power-of-two factor), then 1-x, then the product.
// No allocation inside the loop; x, y, t are pre-allocated by the caller.
static inline void mpfr_step(mpfr_t x, mpfr_t y, mpfr_t t) {
    mpfr_ui_sub(t, 1, x, MPFR_RNDN);   // t = 1 - x  (mpfr_ui_sub(rop, ul, op) = ul - op)
    mpfr_mul_ui(y, x, 4, MPFR_RNDN);   // y = x * 4  (exact)
    mpfr_mul(x, y, t, MPFR_RNDN);      // x = (4x)*(1-x)
}

int main() {
    const int   STEPS    = 400;
    const int   REF_PREC = 2048;
    const char* LANG     = "C++";

    // ---------------- accuracy pass: reference + 3 runs in one loop ----------------
    mpfr_t ref, rt, ry;        // reference trajectory (2048 bits) + scratch
    mpfr_t x128, t128, y128;   // 128-bit run
    mpfr_t x256, t256, y256;   // 256-bit run
    mpfr_t ex, ed, ea;         // error scratch at REF_PREC (no aliasing)
    mpfr_t lg;                 // log10 result (64 bits)
    mpfr_t thr;                // 1e-6 threshold (REF_PREC bits)
    mpfr_t x0src;              // "0.1" at 53 bits -> double start value

    mpfr_init2(ref, REF_PREC);  mpfr_init2(rt, REF_PREC);  mpfr_init2(ry, REF_PREC);
    mpfr_init2(x128, 128);      mpfr_init2(t128, 128);     mpfr_init2(y128, 128);
    mpfr_init2(x256, 256);      mpfr_init2(t256, 256);     mpfr_init2(y256, 256);
    mpfr_init2(ex, REF_PREC);   mpfr_init2(ed, REF_PREC);  mpfr_init2(ea, REF_PREC);
    mpfr_init2(lg, 64);
    mpfr_init2(thr, REF_PREC);
    mpfr_init2(x0src, 53);

    mpfr_set_str(ref,   "0.1",  10, MPFR_RNDN);
    mpfr_set_str(x128,  "0.1",  10, MPFR_RNDN);
    mpfr_set_str(x256,  "0.1",  10, MPFR_RNDN);
    mpfr_set_str(x0src, "0.1",  10, MPFR_RNDN);
    mpfr_set_str(thr,   "1e-6", 10, MPFR_RNDN);
    double xd = mpfr_get_d(x0src, MPFR_RNDN);  // nearest double to "0.1" at 53 bits

    std::vector<std::string> row53, row128, row256;
    int first_bad[3] = {-1, -1, -1};
    char* s = nullptr;

    FILE* fref = fopen("reference.csv", "w");
    if (!fref) { perror("reference.csv"); return 1; }
    fprintf(fref, "step,x\n");
    mpfr_asprintf(&s, "%.59Re", ref);           // 59 digits after '.' = 60 sig digits
    fprintf(fref, "0,%s\n", s);
    mpfr_free_str(s);

    for (int n = 1; n <= STEPS; n++) {
        mpfr_step(ref, ry, rt);                  // reference step
        xd = 4.0 * xd * (1.0 - xd);              // double run (53 bits)
        mpfr_step(x128, y128, t128);             // 128-bit run
        mpfr_step(x256, y256, t256);             // 256-bit run

        mpfr_asprintf(&s, "%.59Re", ref);
        fprintf(fref, "%d,%s\n", n, s);
        mpfr_free_str(s);

        // --- error vs reference, computed at 2048 bits ---
        // double run
        mpfr_set_d(ex, xd, MPFR_RNDN);           // exact widening (53 -> 2048 bits)
        mpfr_sub(ed, ex, ref, MPFR_RNDN);
        mpfr_abs(ea, ed, MPFR_RNDN);
        mpfr_log10(lg, ea, MPFR_RNDN);
        mpfr_asprintf(&s, "%.15Re", lg);
        row53.push_back(std::string(LANG) + ",53," + std::to_string(n) + "," + s);
        mpfr_free_str(s);
        if (first_bad[0] < 0 && mpfr_cmp(ea, thr) > 0) first_bad[0] = n;

        // 128-bit run
        mpfr_set(ex, x128, MPFR_RNDN);           // exact widening (128 -> 2048 bits)
        mpfr_sub(ed, ex, ref, MPFR_RNDN);
        mpfr_abs(ea, ed, MPFR_RNDN);
        mpfr_log10(lg, ea, MPFR_RNDN);
        mpfr_asprintf(&s, "%.15Re", lg);
        row128.push_back(std::string(LANG) + ",128," + std::to_string(n) + "," + s);
        mpfr_free_str(s);
        if (first_bad[1] < 0 && mpfr_cmp(ea, thr) > 0) first_bad[1] = n;

        // 256-bit run
        mpfr_set(ex, x256, MPFR_RNDN);           // exact widening (256 -> 2048 bits)
        mpfr_sub(ed, ex, ref, MPFR_RNDN);
        mpfr_abs(ea, ed, MPFR_RNDN);
        mpfr_log10(lg, ea, MPFR_RNDN);
        mpfr_asprintf(&s, "%.15Re", lg);
        row256.push_back(std::string(LANG) + ",256," + std::to_string(n) + "," + s);
        mpfr_free_str(s);
        if (first_bad[2] < 0 && mpfr_cmp(ea, thr) > 0) first_bad[2] = n;
    }
    fclose(fref);

    FILE* ferr = fopen("errors.csv", "w");
    if (!ferr) { perror("errors.csv"); return 1; }
    fprintf(ferr, "language,bits,step,log10_abs_err\n");
    for (const std::string& r : row53)  fprintf(ferr, "%s\n", r.c_str());
    for (const std::string& r : row128) fprintf(ferr, "%s\n", r.c_str());
    for (const std::string& r : row256) fprintf(ferr, "%s\n", r.c_str());
    fclose(ferr);

    FILE* facc = fopen("accuracy.csv", "w");
    if (!facc) { perror("accuracy.csv"); return 1; }
    fprintf(facc, "language,bits,first_bad_step\n");
    fprintf(facc, "%s,53,%d\n",  LANG, first_bad[0]);
    fprintf(facc, "%s,128,%d\n", LANG, first_bad[1]);
    fprintf(facc, "%s,256,%d\n", LANG, first_bad[2]);
    fclose(facc);

    printf("first step with |x-ref| > 1e-6:  double=%d  mpfr128=%d  mpfr256=%d\n",
           first_bad[0], first_bad[1], first_bad[2]);

    // ---------------- speed pass ----------------
    auto time_double = [](double x0, long long N) -> double {
        double x = x0;
        auto t0 = std::chrono::steady_clock::now();
        for (long long n = 0; n < N; n++) x = 4.0 * x * (1.0 - x);
        auto t1 = std::chrono::steady_clock::now();
        if (x < -1.0) puts("impossible");         // sink: keep the loop alive
        return std::chrono::duration<double>(t1 - t0).count();
    };

    auto time_mpfr = [](int prec, long long N) -> double {
        mpfr_t x, t, y;                           // init once, reuse inside the loop
        mpfr_init2(x, prec); mpfr_init2(t, prec); mpfr_init2(y, prec);
        mpfr_set_str(x, "0.1", 10, MPFR_RNDN);
        auto t0 = std::chrono::steady_clock::now();
        for (long long n = 0; n < N; n++) {
            mpfr_ui_sub(t, 1, x, MPFR_RNDN);
            mpfr_mul_ui(y, x, 4, MPFR_RNDN);
            mpfr_mul(x, y, t, MPFR_RNDN);
        }
        auto t1 = std::chrono::steady_clock::now();
        if (mpfr_sgn(x) < 0) puts("impossible");  // sink
        double sec = std::chrono::duration<double>(t1 - t0).count();
        mpfr_clear(x); mpfr_clear(t); mpfr_clear(y);
        return sec;
    };

    const long long PROBE_N   = 1000000;   // start with N = 1e6, then scale
    const double   TARGET_SEC = 5.0;       // aim ~5 s per timed run (1-30 s is fine)

    auto choose_N = [TARGET_SEC](double probe_sec, long long probe_n) -> long long {
        double ns = probe_sec * 1e9 / static_cast<double>(probe_n);
        long long N = static_cast<long long>(TARGET_SEC * 1e9 / ns);
        if (N < 1000000)       N = 1000000;
        if (N > 10000000000LL) N = 10000000000LL;
        return N;
    };

    long long N53  = choose_N(time_double(xd, PROBE_N), PROBE_N);
    long long N128 = choose_N(time_mpfr(128, PROBE_N),  PROBE_N);
    long long N256 = choose_N(time_mpfr(256, PROBE_N),  PROBE_N);

    double sec53  = time_double(xd, N53);
    double sec128 = time_mpfr(128,  N128);
    double sec256 = time_mpfr(256,  N256);

    FILE* fspd = fopen("speed.csv", "w");
    if (!fspd) { perror("speed.csv"); return 1; }
    fprintf(fspd, "language,bits,N,seconds,ns_per_step\n");
    fprintf(fspd, "%s,53,%lld,%.6f,%.4f\n",  LANG, N53,  sec53,  sec53  * 1e9 / static_cast<double>(N53));
    fprintf(fspd, "%s,128,%lld,%.6f,%.4f\n", LANG, N128, sec128, sec128 * 1e9 / static_cast<double>(N128));
    fprintf(fspd, "%s,256,%lld,%.6f,%.4f\n", LANG, N256, sec256, sec256 * 1e9 / static_cast<double>(N256));
    fclose(fspd);

    printf("speed: 53bit  N=%lld  %.3f s  (%.3f ns/step)\n", N53,  sec53,  sec53  * 1e9 / static_cast<double>(N53));
    printf("speed: 128bit N=%lld  %.3f s  (%.2f ns/step)\n", N128, sec128, sec128 * 1e9 / static_cast<double>(N128));
    printf("speed: 256bit N=%lld  %.3f s  (%.2f ns/step)\n", N256, sec256, sec256 * 1e9 / static_cast<double>(N256));

    mpfr_free_cache();
    mpfr_clear(ref); mpfr_clear(rt); mpfr_clear(ry);
    mpfr_clear(x128); mpfr_clear(t128); mpfr_clear(y128);
    mpfr_clear(x256); mpfr_clear(t256); mpfr_clear(y256);
    mpfr_clear(ex); mpfr_clear(ed); mpfr_clear(ea);
    mpfr_clear(lg); mpfr_clear(thr); mpfr_clear(x0src);
    return 0;
}
