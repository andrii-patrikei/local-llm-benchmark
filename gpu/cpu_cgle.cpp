// cpu_cgle in out W H h steps repeats threads     fp64, or with -DQUAD fp256 (four fp64), 8 points at once with AVX-512
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <immintrin.h>
#include <omp.h>
#include "cgle.h"
typedef double V __attribute__((vector_size(64)));
template <> inline V FMAD(V a, V b, V c) { return (V)_mm512_fmadd_pd((__m512d)a, (__m512d)b, (__m512d)c); }
static inline V times(V a, double s) { return a * s; }
static inline V add(V a, V b) { return a + b; }
static inline V mul(V a, V b) { return a * b; }
static inline V neg(V a) { return -a; }
#ifdef QUAD
typedef quad<V> T; enum { C = 4 };
static inline T rd(double *const *p, long i) { T r; for (int k = 0; k < C; k++) r.v[k] = (V)_mm512_loadu_pd(p[k] + i); return r; }
static inline void wr(double *const *p, long i, T v, bool st) { for (int k = 0; k < C; k++) if (st) _mm512_stream_pd(p[k] + i, (__m512d)v.v[k]); else _mm512_store_pd(p[k] + i, (__m512d)v.v[k]); }
static inline T part(double s, int by3) { T r; V o = s - V{}; if (by3) { third(r, V{} + 1.0); r = times(r, s); } else whole(r, o); return r; }
#else
typedef V T; enum { C = 1 };
static inline T rd(double *const *p, long i) { return (V)_mm512_loadu_pd(p[0] + i); }
static inline void wr(double *const *p, long i, T v, bool st) { if (st) _mm512_stream_pd(p[0] + i, (__m512d)v); else _mm512_store_pd(p[0] + i, (__m512d)v); }
static inline T part(double s, int by3) { return (by3 ? s / 3 : s) - V{}; }
#endif
int main(int k, char **v) {
  if (k != 9) return 2;
  int W = atoi(v[3]), H = atoi(v[4]), steps = atoi(v[6]), reps = atoi(v[7]); double h = atof(v[5]); omp_set_num_threads(atoi(v[8]));
  if (W % 8) return 3;
  long P = W + 16, n = P * H; double *mem[3][2 * C];                    // 8 extra columns on both sides hold the other edge
  for (auto &a : mem) for (auto &p : a) { p = (double *)aligned_alloc(64, (n + 64) * 8);
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) memset(p + y * P, 0, P * 8); }
  std::vector<double> in(size_t(2) * C * W * H); FILE *f = fopen(v[1], "rb"); if (!f || fread(in.data(), 8, in.size(), f) != in.size()) { perror("in"); return 1; } fclose(f);
  double *S[2 * C], *A[2 * C], *B[2 * C]; bool st = double(n) * 48 * C > 50e6;      // does not fit into the cache: write past it
  auto edge = [&](double *const *p, int y) { for (int c = 0; c < 2 * C; c++) { double *q = p[c] + y * P; q[7] = q[7 + W]; q[8 + W] = q[8]; } };
  std::vector<double> t;
  for (int r = 0; r < reps; r++) {
    for (int c = 0; c < 2 * C; c++) { S[c] = mem[0][c]; A[c] = mem[1][c]; B[c] = mem[2][c]; for (int y = 0; y < H; y++) memcpy(S[c] + y * P + 8, &in[(size_t(c) * H + y) * W], W * 8); }
    for (int y = 0; y < H; y++) edge(S, y);
    double t0 = omp_get_wtime();
#pragma omp parallel
    for (int s = 0; s < steps; s++) {
      for (int g = 0; g < 4; g++) {
        double *const *u = g == 0 ? S : g == 2 ? B : A, *const *o = g == 0 || g == 2 ? A : B;
        const double sc[4] = {h / 4, h, h / 2, h}; T c = part(sc[g], g == 1);
#pragma omp for schedule(static)
        for (int y = 0; y < H; y++) {
          long m = y * P + 8, up = (y ? y - 1 : H - 1) * P + 8, dn = (y < H - 1 ? y + 1 : 0) * P + 8;
          for (long x = 0; x < W; x += 8) {
            T ox, oy, nx = add(add(rd(u, m + x - 1), rd(u, m + x + 1)), add(rd(u, up + x), rd(u, dn + x))), ny = add(add(rd(u + C, m + x - 1), rd(u + C, m + x + 1)), add(rd(u + C, up + x), rd(u + C, dn + x)));
            point<T, double>(rd(S, m + x), rd(S + C, m + x), rd(u, m + x), rd(u + C, m + x), nx, ny, c, ox, oy); wr(o, m + x, ox, st); wr(o + C, m + x, oy, st);
          }
          if (st) _mm_sfence();
          edge(o, y);
        }
      }
#pragma omp single
      for (int c = 0; c < 2 * C; c++) std::swap(S[c], B[c]);
    }
    t.push_back(omp_get_wtime() - t0);
  }
  std::sort(t.begin(), t.end()); printf("%.9g\n", t[reps / 2]);
  for (int c = 0; c < 2 * C; c++) for (int y = 0; y < H; y++) memcpy(&in[(size_t(c) * H + y) * W], S[c] + y * P + 8, W * 8);
  f = fopen(v[2], "wb"); if (!f || fwrite(in.data(), 8, in.size(), f) != in.size()) return 1; fclose(f);
}
