// Logistic map benchmark: x(n+1)=4x(1-x), x0="0.1". MPFR 4.2.1, RNDN everywhere.
#include <mpfr.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
const int STEPS = 400;
static void step_mp(mpfr_t x, mpfr_t t) {      // t: scratch, same precision
  mpfr_ui_sub(t, 1, x, MPFR_RNDN);              // t = 1 - x
  mpfr_mul(x, x, t, MPFR_RNDN);                 // x = x*t
  mpfr_mul_2ui(x, x, 2, MPFR_RNDN);             // x *= 4 (exact)
}
int main() {
  // Reference at 2048 bits
  std::vector<mpfr_t> ref(STEPS + 1);
  mpfr_t t; mpfr_init2(t, 2048);
  for (auto& r : ref) mpfr_init2(r, 2048);
  mpfr_set_str(ref[0], "0.1", 10, MPFR_RNDN);
  for (int n = 1; n <= STEPS; ++n) { mpfr_set(ref[n], ref[n-1], MPFR_RNDN); step_mp(ref[n], t); }
  FILE* f = fopen("reference.csv", "w"); fprintf(f, "step,x\n");
  for (int n = 0; n <= STEPS; ++n) mpfr_fprintf(f, "%d,%.59Re\n", n, ref[n]);  // 60 sig digits
  fclose(f);

  FILE* fe = fopen("errors.csv", "w"); fprintf(fe, "language,bits,step,log10_abs_err\n");
  FILE* fa = fopen("accuracy.csv", "w"); fprintf(fa, "language,bits,first_bad_step\n");
  mpfr_t d; mpfr_init2(d, 2048);
  auto record = [&](int bits, auto getx) {   // getx(n, d) sets d = x(n) exactly at 2048 bits
    int first = -1;
    for (int n = 0; n <= STEPS; ++n) {
      getx(n, d);
      mpfr_sub(d, d, ref[n], MPFR_RNDN); mpfr_abs(d, d, MPFR_RNDN);
      double e = mpfr_get_d(d, MPFR_RNDN);
      if (first < 0 && e > 1e-6) first = n;
      if (e == 0) fprintf(fe, "C++,%d,%d,NA\n", bits, n);
      else fprintf(fe, "C++,%d,%d,%.6f\n", bits, n, std::log10(e));
    }
    fprintf(fa, "C++,%d,%d\n", bits, first);
    printf("bits=%d first_bad_step=%d\n", bits, first);
  };
  // double
  std::vector<double> xd(STEPS + 1); xd[0] = 0.1;
  for (int n = 1; n <= STEPS; ++n) xd[n] = 4.0 * xd[n-1] * (1.0 - xd[n-1]);
  record(53, [&](int n, mpfr_t o) { mpfr_set_d(o, xd[n], MPFR_RNDN); });
  for (int p : {128, 256}) {
    std::vector<mpfr_t> xs(STEPS + 1); mpfr_t s; mpfr_init2(s, p);
    for (auto& v : xs) mpfr_init2(v, p);
    mpfr_set_str(xs[0], "0.1", 10, MPFR_RNDN);
    for (int n = 1; n <= STEPS; ++n) { mpfr_set(xs[n], xs[n-1], MPFR_RNDN); step_mp(xs[n], s); }
    record(p, [&](int n, mpfr_t o) { mpfr_set(o, xs[n], MPFR_RNDN); });
    for (auto& v : xs) mpfr_clear(v);
    mpfr_clear(s);
  }
  fclose(fe); fclose(fa);

  // Speed
  FILE* fs = fopen("speed.csv", "w"); fprintf(fs, "language,bits,N,seconds,ns_per_step\n");
  for (int p : {53, 128, 256}) {
    long N = 1000000; double sec = 0, chk = 0;
    while (true) {
      auto t0 = std::chrono::steady_clock::now();
      if (p == 53) {
        volatile double seed = 0.1; double x = seed;
        for (long i = 0; i < N; ++i) x = 4.0 * x * (1.0 - x);
        chk = x;
      } else {
        mpfr_t x, s; mpfr_init2(x, p); mpfr_init2(s, p);
        mpfr_set_str(x, "0.1", 10, MPFR_RNDN);
        for (long i = 0; i < N; ++i) step_mp(x, s);
        chk = mpfr_get_d(x, MPFR_RNDN); mpfr_clear(x); mpfr_clear(s);
      }
      sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (sec >= 1.0) break;
      N *= (sec < 0.05) ? 20 : (long)std::ceil(1.5 / sec);
    }
    fprintf(fs, "C++,%d,%ld,%.6f,%.3f\n", p, N, sec, sec * 1e9 / N);
    printf("bits=%d N=%ld sec=%.3f ns/step=%.3f (final x=%.4f)\n", p, N, sec, sec * 1e9 / N, chk);
  }
  fclose(fs);
  for (auto& r : ref) mpfr_clear(r);
  mpfr_clear(t); mpfr_clear(d);
}
