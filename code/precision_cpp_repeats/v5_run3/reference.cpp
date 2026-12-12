
// reference.cpp - logistic map x_{n+1} = 4*x_n*(1-x_n), x_0 = 0.1,
// 400 steps (steps 0..399) at 2048-bit MPFR, round-to-nearest.
// Writes reference.csv: step,x  with x as a decimal string of 60 significant digits.
#include <mpfr.h>
#include <cstdio>
#include <cstdlib>

int main() {
    const int STEPS = 400;
    const mpfr_prec_t PREC = 2048;
    mpfr_t x, t, four;
    mpfr_init2(x, PREC);
    mpfr_init2(t, PREC);
    mpfr_init2(four, PREC);
    mpfr_set_ui(four, 4, MPFR_RNDN);
    if (mpfr_set_str(x, "0.1", 10, MPFR_RNDN) != 0) {
        fprintf(stderr, "mpfr_set_str failed\n");
        return 1;
    }
    FILE* f = fopen("reference.csv", "w");
    if (!f) { perror("reference.csv"); return 1; }
    fprintf(f, "step,x\n");
    char* s = nullptr;
    for (int n = 0; n < STEPS; ++n) {
        // %.59Re: mpfr_t argument ('R' type), 59 digits after the point = 60 significant digits
        mpfr_asprintf(&s, "%.59Re", x);
        fprintf(f, "%d,%s\n", n, s);
        free(s);
        mpfr_ui_sub(t, 1, x, MPFR_RNDN);   // t = 1 - x
        mpfr_mul(t, x, t, MPFR_RNDN);      // t = x*(1-x)
        mpfr_mul(x, four, t, MPFR_RNDN);   // x = 4*x*(1-x)
    }
    fclose(f);
    mpfr_clears(x, t, four, NULL);
    printf("reference.csv written: %d steps at %lu bits\n", STEPS, (unsigned long)PREC);
    return 0;
}
