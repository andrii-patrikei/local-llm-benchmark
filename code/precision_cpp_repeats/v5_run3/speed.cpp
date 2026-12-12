
// speed.cpp - time the logistic map x <- 4*x*(1-x) at double (53 bits),
// 128 and 256-bit MPFR. No MPFR allocation inside the loop (all variables
// initialized once). 3 timed iterations, the best is reported.
// usage: speed <prec|0=double> <N> [--write]
//   with --write, appends language,bits,N,seconds,ns_per_step to speed.csv
#include <mpfr.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>

static void ensure_header(const char* path, const char* header) {
    struct stat st;
    if (stat(path, &st) == 0 && st.st_size > 0) return;
    FILE* f = fopen(path, "a");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fprintf(f, "%s\n", header);
    fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <prec|0=double> <N> [--write]\n", argv[0]);
        return 1;
    }
    long prec = std::atol(argv[1]);
    long long N = std::atoll(argv[2]);
    bool write = (argc > 3 && std::strcmp(argv[3], "--write") == 0);
    if (N <= 0 || (prec != 0 && prec < 2)) {
        fprintf(stderr, "invalid prec/N\n");
        return 1;
    }
    const int bits = (prec == 0) ? 53 : (int)prec;
    double best = 0.0;

    if (prec == 0) {
        for (int rep = 0; rep < 3; ++rep) {
            double x = strtod("0.1", nullptr);
            auto t0 = std::chrono::steady_clock::now();
            for (long long i = 0; i < N; ++i) {
                x = (4.0 * x) * (1.0 - x);
            }
            auto t1 = std::chrono::steady_clock::now();
            volatile double sink = x;   // use the result so the loop is not optimized away
            (void)sink;
            double s = std::chrono::duration<double>(t1 - t0).count();
            if (rep == 0 || s < best) best = s;
            printf("rep %d: %.6f s  (%.4f ns/step)\n", rep, s, s * 1e9 / (double)N);
        }
    } else {
        mpfr_t x, t, four;
        mpfr_init2(x, (mpfr_prec_t)prec);
        mpfr_init2(t, (mpfr_prec_t)prec);
        mpfr_init2(four, (mpfr_prec_t)prec);
        mpfr_set_ui(four, 4, MPFR_RNDN);
        for (int rep = 0; rep < 3; ++rep) {
            mpfr_set_str(x, "0.1", 10, MPFR_RNDN);   // reset from the string
            auto t0 = std::chrono::steady_clock::now();
            for (long long i = 0; i < N; ++i) {
                mpfr_ui_sub(t, 1, x, MPFR_RNDN);
                mpfr_mul(t, x, t, MPFR_RNDN);
                mpfr_mul(x, four, t, MPFR_RNDN);
            }
            auto t1 = std::chrono::steady_clock::now();
            volatile double sink = mpfr_get_d(x, MPFR_RNDN);  // use the result
            (void)sink;
            double s = std::chrono::duration<double>(t1 - t0).count();
            if (rep == 0 || s < best) best = s;
            printf("rep %d: %.6f s  (%.4f ns/step)\n", rep, s, s * 1e9 / (double)N);
        }
        mpfr_clears(x, t, four, NULL);
    }

    double ns = best * 1e9 / (double)N;
    printf("BEST: %.6f s -> %.4f ns/step (bits=%d, N=%lld)\n", best, ns, bits, N);
    if (write) {
        ensure_header("speed.csv", "language,bits,N,seconds,ns_per_step");
        FILE* f = fopen("speed.csv", "a");
        if (!f) { fprintf(stderr, "cannot open speed.csv\n"); return 1; }
        fprintf(f, "C++,%d,%lld,%.6f,%.4f\n", bits, N, best, ns);
        fclose(f);
        printf("appended to speed.csv\n");
    }
    return 0;
}
