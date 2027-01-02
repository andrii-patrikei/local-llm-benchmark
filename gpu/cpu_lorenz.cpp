// cpu_lorenz W H r0 dr s0 ds h nudge warm steps out threads       fp64, 8 runs at a time in every thread (AVX-512)
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <omp.h>
#ifndef WIDE
#define WIDE 8
#endif
typedef double V __attribute__((vector_size(WIDE * 8)));
#include "lorenz.h"
static V all(double x) { return x - V{}; }
int main(int k, char **v) {
  if (k != 13) return 2;
  int W = atoi(v[1]), H = atoi(v[2]), warm = atoi(v[9]), steps = atoi(v[10]), n = W * H; double r0 = atof(v[3]), dr = atof(v[4]), s0 = atof(v[5]), ds = atof(v[6]), h = atof(v[7]), nudge = atof(v[8]);
  omp_set_num_threads(atoi(v[12])); std::vector<double> o(2 * n + 2 * WIDE);      // exponent, then x at the end
  double t = omp_get_wtime();
#pragma omp parallel for schedule(dynamic, 1)
  for (int c = 0; c < n; c += WIDE) {
    V q[7] = {all(1 + nudge), all(1), all(1), all(1), all(0), all(0), all(0)}, s, r, b = all(8.0 / 3.0), six = all(1.0 / 6.0);
    for (int i = 0; i < WIDE; i++) { s[i] = s0 + ((c + i) / W) * ds; r[i] = r0 + ((c + i) % W) * dr; }
    for (int m = 0; m < warm + steps; m += 8) {
      for (int i = 0; i < 8; i++) rk4(q, s, r, b, six, h);
      V l = q[3] * q[3] + q[4] * q[4] + q[5] * q[5];
      for (int i = 0; i < WIDE; i++) { double a = 1 / sqrt(l[i]); l[i] = a; if (m >= warm) q[6][i] -= log(a); }
      q[3] *= l; q[4] *= l; q[5] *= l;
    }
    for (int i = 0; i < WIDE && c + i < n; i++) { o[c + i] = q[6][i] / (steps ? steps * h : 1); o[n + c + i] = q[0][i]; }
  }
  printf("%.9g\n", omp_get_wtime() - t);
  FILE *f = fopen(v[11], "wb"); if (!f || fwrite(o.data(), 8, 2 * n, f) != size_t(2 * n)) return 1; fclose(f);
}
