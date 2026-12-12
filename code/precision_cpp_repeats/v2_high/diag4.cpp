// diag4.cpp -- verify the exact MPFR calls the benchmark uses (no mpfr_get_str).
#include <stdio.h>
#include <mpfr.h>
#include <stdlib.h>
#include <string>

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    mpfr_t x, t, l, e, thr, big;
    mpfr_init2(x, 64); mpfr_init2(t, 64); mpfr_init2(l, 64);
    mpfr_init2(e, 64); mpfr_init2(thr, 64); mpfr_init2(big, 2048);
    char* s = nullptr;

    int rc = mpfr_set_str(x, "0.3", 10, MPFR_RNDN);
    printf("set_str rc = %d, get_d = %.17g\n", rc, mpfr_get_d(x, MPFR_RNDN));
    int rc2 = mpfr_asprintf(&s, "%.20Re", x);
    printf("asprintf %%.20Re = %s (rc=%d)\n", s ? s : "(null)", rc2);
    if (s) free(s);

    mpfr_ui_sub(t, 1, x, MPFR_RNDN);           // t = 1 - x
    mpfr_asprintf(&s, "%.20Re", t); printf("ui_sub(1, 0.3) = %s  (expect 0.7)\n", s ? s : "(null)"); free(s);
    mpfr_mul_ui(t, x, 4, MPFR_RNDN);           // t = x * 4
    mpfr_asprintf(&s, "%.20Re", t); printf("mul_ui(0.3, 4) = %s  (expect 1.2)\n", s ? s : "(null)"); free(s);

    mpfr_set_str(x, "123.456", 10, MPFR_RNDN);
    mpfr_asprintf(&s, "%.5Re", x);  printf("%%.5Re  of 123.456 = %s\n", s ? s : "(null)"); free(s);
    mpfr_asprintf(&s, "%.59Re", x);
    if (s) {
        std::string out(s);
        size_t dot = out.find('.'), ep = out.find('e');
        printf("%%.59Re digits after '.' = %zu (59 => 60 significant digits)\n", ep - dot - 1);
        free(s);
    }

    mpfr_set_str(x, "0.1", 10, MPFR_RNDN);
    mpfr_log10(l, x, MPFR_RNDN);
    mpfr_asprintf(&s, "%.20Re", l); printf("log10(0.1) = %s  (expect ~-1)\n", s ? s : "(null)"); free(s);

    mpfr_set_str(thr, "1e-6", 10, MPFR_RNDN);
    mpfr_set_str(x, "2e-6", 10, MPFR_RNDN);
    mpfr_abs(e, x, MPFR_RNDN);
    printf("cmp(|2e-6|, 1e-6) = %d  (expect >0)\n", mpfr_cmp(e, thr));
    mpfr_set_str(x, "5e-7", 10, MPFR_RNDN);
    mpfr_abs(e, x, MPFR_RNDN);
    printf("cmp(|5e-7|, 1e-6) = %d  (expect <0)\n", mpfr_cmp(e, thr));

    mpfr_set_d(big, 0.1, MPFR_RNDN);           // exact: double -> 2048 bits
    mpfr_asprintf(&s, "%.62Re", big);
    printf("set_d(0.1)@2048 = %s\n", s ? s : "(null)"); free(s);
    printf("exact double 0.1 = 1.000000000000000055511151231257827021181583404541015625e-1\n");

    mpfr_free_cache();
    mpfr_clear(x); mpfr_clear(t); mpfr_clear(l); mpfr_clear(e); mpfr_clear(thr); mpfr_clear(big);
    return 0;
}
