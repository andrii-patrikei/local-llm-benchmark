
#include <mpfr.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
int main() {
    printf("MPFR version: %s\n", mpfr_get_version());
    mpfr_t x, a, b, ym;
    mpfr_exp_t e = 0;
    mpfr_inits2(64, x, (mpfr_ptr)0);
    const char* tests[] = {"0.1", "0.36", "400"};
    for (int i = 0; i < 3; i++) {
        mpfr_set_str(x, tests[i], 10, MPFR_RNDN);
        mpfr_exp_t e = 0;
        char* d = mpfr_get_str(nullptr, &e, 10, 12, x, MPFR_RNDN);
        printf("%s -> digits=%s exp=%ld\n", tests[i], d, (long)e);
        mpfr_free_str(d);
    }
    // set_str rounds to DESTINATION precision? init a at 53, b at 128
    mpfr_inits2(53, a, (mpfr_ptr)0);
    mpfr_inits2(128, b, (mpfr_ptr)0);
    mpfr_set_str(a, "0.1", 10, MPFR_RNDN);
    mpfr_set_str(b, "0.1", 10, MPFR_RNDN);
    printf("prec(a)=%ld prec(b)=%ld\n", (long)mpfr_get_prec(a), (long)mpfr_get_prec(b));
    // compare a with strtod("0.1") bit-for-bit
    double xd = strtod("0.1", nullptr);
    printf("a == strtod(0.1)? %d\n", mpfr_cmp_d(a, xd) == 0);
    // 0.36 check: 4*0.1*0.9 in double
    double y = 4.0 * xd * (1.0 - xd);
    mpfr_inits2(64, ym, (mpfr_ptr)0);
    mpfr_set_d(ym, y, MPFR_RNDN);
    char* d = mpfr_get_str(nullptr, &e, 10, 20, ym, MPFR_RNDN);
    printf("double step1 = %s e%ld\n", d, (long)e);
    mpfr_free_str(d);
    mpfr_clears(x, a, b, ym, (mpfr_ptr)0);
    return 0;
}
