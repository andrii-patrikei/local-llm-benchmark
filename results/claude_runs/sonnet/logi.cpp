// Logistic map accuracy + speed with MPFR. C++17.
#include <mpfr.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static const int STEPS = 400;
static const mpfr_rnd_t R = MPFR_RNDN;

// one step: x = 4*x*(1-x), all RNDN. t is scratch.
static inline void step(mpfr_t x, mpfr_t t) {
  mpfr_ui_sub(t, 1, x, R);
  mpfr_mul(x, x, t, R);
  mpfr_mul_ui(x, x, 4, R);
}

// trajectory x(0..STEPS) at given precision
static std::vector<std::string> dummy;
static void run_mpfr(int bits, mpfr_t *traj) {  // traj[0..STEPS] already inited at 'bits'
  mpfr_t t; mpfr_init2(t, bits);
  mpfr_set_str(traj[0], "0.1", 10, R);
  for (int n = 1; n <= STEPS; n++) {
    mpfr_set(traj[n], traj[n - 1], R);
    step(traj[n], t);
  }
  mpfr_clear(t);
}

static double now() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

int main() {
  // ---- reference at 2048 bits (and a 3072-bit check of the reference) ----
  mpfr_t ref[STEPS + 1], chk[STEPS + 1];
  for (int i = 0; i <= STEPS; i++) { mpfr_init2(ref[i], 2048); mpfr_init2(chk[i], 3072); }
  run_mpfr(2048, ref);
  run_mpfr(3072, chk);
  {
    mpfr_t d; mpfr_init2(d, 64);
    double worst = -1e9;
    for (int i = 0; i <= STEPS; i++) {
      mpfr_sub(d, ref[i], chk[i], R); mpfr_abs(d, d, R);
      if (mpfr_zero_p(d)) continue;
      mpfr_log10(d, d, R);
      double l = mpfr_get_d(d, R);
      if (l > worst) worst = l;
    }
    printf("reference self-check (2048 vs 3072 bits): max log10|diff| = %.1f\n", worst);
    mpfr_clear(d);
  }
  {
    FILE *f = fopen("reference.csv", "w");
    fprintf(f, "step,x\n");
    for (int i = 0; i <= STEPS; i++) {
      mpfr_exp_t e; char *s = mpfr_get_str(nullptr, &e, 10, 60, ref[i], R);
      // s = optional '-' + 60 digits, value = 0.DIGITS * 10^e ; write as scientific d.ddd e(e-1)
      std::string str(s); std::string sign;
      if (str[0] == '-') { sign = "-"; str = str.substr(1); }
      fprintf(f, "%d,%s%c.%se%ld\n", i, sign.c_str(), str[0], str.c_str() + 1, (long)(e - 1));
      mpfr_free_str(s);
    }
    fclose(f);
  }

  // ---- accuracy ----
  FILE *fe = fopen("errors.csv", "w"), *fa = fopen("accuracy.csv", "w");
  fprintf(fe, "language,bits,step,log10_abs_err\n");
  fprintf(fa, "language,bits,first_bad_step\n");
  mpfr_t e, lg, thr; mpfr_init2(e, 2048); mpfr_init2(lg, 64); mpfr_init2(thr, 64);
  mpfr_set_str(thr, "1e-6", 10, R);
  int bitsList[3] = {53, 128, 256};
  for (int k = 0; k < 3; k++) {
    int bits = bitsList[k];
    int first_bad = -1;
    std::vector<double> dtraj(STEPS + 1);
    mpfr_t tr[STEPS + 1];
    if (bits == 53) {
      double x = std::strtod("0.1", nullptr);  // double analogue of string "0.1"
      dtraj[0] = x;
      for (int n = 1; n <= STEPS; n++) { x = 4.0 * x * (1.0 - x); dtraj[n] = x; }
    } else {
      for (int i = 0; i <= STEPS; i++) mpfr_init2(tr[i], bits);
      run_mpfr(bits, tr);
    }
    for (int n = 0; n <= STEPS; n++) {
      if (bits == 53) mpfr_set_d(e, dtraj[n], R); else mpfr_set(e, tr[n], R);  // exact (e has 2048 bits)
      mpfr_sub(e, e, ref[n], R); mpfr_abs(e, e, R);
      if (n >= 1) {
        if (mpfr_zero_p(e)) fprintf(fe, "C++,%d,%d,-inf\n", bits, n);
        else { mpfr_log10(lg, e, R); fprintf(fe, "C++,%d,%d,%.6f\n", bits, n, mpfr_get_d(lg, R)); }
      }
      if (first_bad < 0 && mpfr_cmp(e, thr) > 0) first_bad = n;
    }
    fprintf(fa, "C++,%d,%d\n", bits, first_bad);
    printf("bits=%d first_bad_step=%d\n", bits, first_bad);
    if (bits != 53) for (int i = 0; i <= STEPS; i++) mpfr_clear(tr[i]);
  }
  fclose(fe); fclose(fa);

  // ---- speed ----
  FILE *fs = fopen("speed.csv", "w");
  fprintf(fs, "language,bits,N,seconds,ns_per_step\n");
  long long Ns[3] = {2000000000LL, 30000000LL, 20000000LL};  // tuned to 1..30 s
  for (int k = 0; k < 3; k++) {
    int bits = bitsList[k]; long long N = Ns[k];
    double sec, fin;
    if (bits == 53) {
      volatile double x = std::strtod("0.1", nullptr);
      double xv = x;
      double t0 = now();
      for (long long i = 0; i < N; i++) xv = 4.0 * xv * (1.0 - xv);
      sec = now() - t0; fin = xv;
    } else {
      mpfr_t x, t; mpfr_init2(x, bits); mpfr_init2(t, bits);
      mpfr_set_str(x, "0.1", 10, R);
      double t0 = now();
      for (long long i = 0; i < N; i++) step(x, t);
      sec = now() - t0; fin = mpfr_get_d(x, R);
      mpfr_clear(x); mpfr_clear(t);
    }
    printf("bits=%d N=%lld sec=%.3f ns/step=%.2f (final x=%.6f)\n", bits, N, sec, sec / N * 1e9, fin);
    fprintf(fs, "C++,%d,%lld,%.4f,%.3f\n", bits, N, sec, sec / N * 1e9);
  }
  fclose(fs);
  return 0;
}
