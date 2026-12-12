
// accuracy.cpp - logistic map at double (53 bits), 128 and 256 bits vs a
// 2048-bit MPFR reference (recomputed internally with the same algorithm).
// x0 is created from the STRING "0.1" at the target precision
// (mpfr_set_str for MPFR runs, strtod for the double run - both correctly
// rounded from the string). All operations round-to-nearest (MPFR_RNDN).
// Appends rows to errors.csv  (language,bits,step,log10_abs_err)
// and accuracy.csv (language,bits,first_bad_step).
#include <mpfr.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>

static const int STEPS = 400;
static const mpfr_prec_t REF_PREC = 2048;
static const double THRESH = 1e-6;

// append a header line only if the file is new or empty (append-friendly)
static void ensure_header(const char* path, const char* header) {
    struct stat st;
    if (stat(path, &st) == 0 && st.st_size > 0) return;
    FILE* f = fopen(path, "a");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fprintf(f, "%s\n", header);
    fclose(f);
}

// one step of the map: x <- 4*x*(1-x), rounding only in the x*(1-x) product
// (multiplication by 4 is exact, so this equals (4*x)*(1-x) bitwise)
static inline void step_mpfr(mpfr_t x, mpfr_t t, mpfr_t four) {
    mpfr_ui_sub(t, 1, x, MPFR_RNDN);
    mpfr_mul(t, x, t, MPFR_RNDN);
    mpfr_mul(x, four, t, MPFR_RNDN);
}

// measure |x - ref| at REF_PREC, write its log10, test the threshold
static void record_step(mpfr_t x_at_prec, mpfr_t r, FILE* ferr, int bits, int n,
                        int& first_bad) {
    mpfr_t e, err, lg;
    mpfr_init2(e, REF_PREC);
    mpfr_init2(err, REF_PREC);
    mpfr_init2(lg, REF_PREC);
    mpfr_set(e, x_at_prec, MPFR_RNDN);            // exact widening (bits <= 2048)
    mpfr_sub(err, e, r, MPFR_RNDN);
    mpfr_abs(err, err, MPFR_RNDN);
    double lg10;
    if (mpfr_sgn(err) > 0) {
        mpfr_log10(lg, err, MPFR_RNDN);
        lg10 = mpfr_get_d(lg, MPFR_RNDN);
    } else {
        lg10 = -INFINITY;
    }
    fprintf(ferr, "C++,%d,%d,%.12g\n", bits, n, lg10);
    if (first_bad < 0 && mpfr_cmp_d(err, THRESH) > 0) first_bad = n;
    mpfr_clears(e, err, lg, NULL);
}

static void run_mpfr(int bits, const char* errors_path, const char* accuracy_path) {
    FILE* ferr = fopen(errors_path, "a");
    if (!ferr) { fprintf(stderr, "cannot open %s\n", errors_path); exit(1); }
    mpfr_t x, t, four;          // candidate at 'bits' precision
    mpfr_t r, rt, rfour;        // reference at REF_PREC (own scratch!)
    mpfr_init2(x, bits);
    mpfr_init2(t, bits);
    mpfr_init2(four, bits);
    mpfr_init2(r, REF_PREC);
    mpfr_init2(rt, REF_PREC);
    mpfr_init2(rfour, REF_PREC);
    mpfr_set_ui(four, 4, MPFR_RNDN);
    mpfr_set_ui(rfour, 4, MPFR_RNDN);
    if (mpfr_set_str(x, "0.1", 10, MPFR_RNDN) != 0) { fprintf(stderr, "set_str x\n"); exit(1); }
    if (mpfr_set_str(r, "0.1", 10, MPFR_RNDN) != 0) { fprintf(stderr, "set_str r\n"); exit(1); }
    int first_bad = -1;
    for (int n = 0; n < STEPS; ++n) {
        record_step(x, r, ferr, bits, n, first_bad);
        step_mpfr(x, t, four);
        step_mpfr(r, rt, rfour);
    }
    fclose(ferr);
    FILE* facc = fopen(accuracy_path, "a");
    if (!facc) { fprintf(stderr, "cannot open %s\n", accuracy_path); exit(1); }
    fprintf(facc, "C++,%d,%d\n", bits, first_bad);
    fclose(facc);
    mpfr_clears(x, t, four, r, rt, rfour, NULL);
    printf("MPFR %3d bits: first_bad_step = %d\n", bits, first_bad);
}

static void run_double(const char* errors_path, const char* accuracy_path) {
    FILE* ferr = fopen(errors_path, "a");
    if (!ferr) { fprintf(stderr, "cannot open %s\n", errors_path); exit(1); }
    double x = strtod("0.1", nullptr);   // correctly rounded double from the string
    mpfr_t r, t, four, xw;
    mpfr_init2(r, REF_PREC);
    mpfr_init2(t, REF_PREC);
    mpfr_init2(four, REF_PREC);
    mpfr_init2(xw, 53);
    mpfr_set_ui(four, 4, MPFR_RNDN);
    mpfr_set_str(r, "0.1", 10, MPFR_RNDN);
    int first_bad = -1;
    for (int n = 0; n < STEPS; ++n) {
        mpfr_set_d(xw, x, MPFR_RNDN);    // exact: double -> 53-bit mpfr
        record_step(xw, r, ferr, 53, n, first_bad);
        x = (4.0 * x) * (1.0 - x);
        step_mpfr(r, t, four);
    }
    fclose(ferr);
    FILE* facc = fopen(accuracy_path, "a");
    if (!facc) { fprintf(stderr, "cannot open %s\n", accuracy_path); exit(1); }
    fprintf(facc, "C++,53,%d\n", first_bad);
    fclose(facc);
    mpfr_clears(r, t, four, xw, NULL);
    printf("double (53 bits): first_bad_step = %d\n", first_bad);
}

// cross-check reference.csv against the internally recomputed reference
static void verify_reference_csv() {
    FILE* f = fopen("reference.csv", "r");
    if (!f) { printf("NOTE: reference.csv not found, skipping verification\n"); return; }
    char line[256];
    if (!fgets(line, sizeof(line), f)) { fclose(f); return; }  // header
    mpfr_t r, t, four;
    mpfr_init2(r, REF_PREC);
    mpfr_init2(t, REF_PREC);
    mpfr_init2(four, REF_PREC);
    mpfr_set_ui(four, 4, MPFR_RNDN);
    mpfr_set_str(r, "0.1", 10, MPFR_RNDN);
    int n = 0, rows = 0;
    double maxdiff = 0.0;
    while (fgets(line, sizeof(line), f)) {
        int step = 0; char xs[160];
        if (sscanf(line, "%d,%159s", &step, xs) != 2) continue;
        if (step != n) printf("NOTE: step mismatch at row %d (got %d)\n", rows, step);
        double refd = mpfr_get_d(r, MPFR_RNDN);
        double csvd = strtod(xs, nullptr);
        double d = fabs(refd - csvd);
        if (d > maxdiff) maxdiff = d;
        step_mpfr(r, t, four);
        ++n; ++rows;
    }
    fclose(f);
    mpfr_clears(r, t, four, NULL);
    printf("reference.csv check: %d rows, max |csv - internal ref| (as double) = %.3g\n",
           rows, maxdiff);
}

int main(int argc, char** argv) {
    const char* errors_path   = (argc > 1) ? argv[1] : "errors.csv";
    const char* accuracy_path = (argc > 2) ? argv[2] : "accuracy.csv";
    ensure_header(errors_path, "language,bits,step,log10_abs_err");
    ensure_header(accuracy_path, "language,bits,first_bad_step");
    verify_reference_csv();
    run_double(errors_path, accuracy_path);
    run_mpfr(128, errors_path, accuracy_path);
    run_mpfr(256, errors_path, accuracy_path);
    return 0;
}
