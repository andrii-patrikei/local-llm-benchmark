// The programs of the card. kernels.fatbin is this file, built for Titan V / V100 (sm_70), RTX 30 (sm_86) and RTX 40 (sm_89):
// nvcc -O3 -std=c++17 --fatbin -gencode arch=compute_70,code=[sm_70,compute_70] -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 kernels.cu -o kernels.fatbin
#include "pixel.h"
// y0 is the first line of a band: a picture is done in bands, because Windows stops a card that is busy for 2 seconds
#define PIXEL int x = blockIdx.x * 8 + threadIdx.x, y = y0 + blockIdx.y * 8 + threadIdx.y; if (x >= W || y >= H) return; int p = y * W + x;
#define KERNELS(T, NAME) \
extern "C" __global__ void direct_##NAME(int *o, int W, int H, int y0, int N, double s, double cr, double ci) { PIXEL \
  o[p] = direct_px<T>(T(cr) + T((x - W / 2 + .5) * s), T(ci) + T((y - H / 2 + .5) * s), N); } \
extern "C" __global__ void perturb_##NAME(int *o, const T *Z, int L, int W, int H, int y0, int N, double s) { PIXEL \
  o[p] = perturb_px<T>(Z, L, T((x - W / 2 + .5) * s), T((y - H / 2 + .5) * s), N); } \
extern "C" __global__ void replay_##NAME(int *o, const int *cnt, int even, int W, int H, int y0, double X, double Y) { PIXEL \
  o[p] = replay_px<T>(T(X), T(Y), T(x) * T(1e-9), T(y) * T(1e-9), even ? even : cnt[p]); }
KERNELS(float, fp32)
KERNELS(double, fp64)
#include "skip.h"
#define SKIP(T, NAME) \
extern "C" __global__ void skip_##NAME(int *o, const T *Z, int L, const Jump<T> *J, const int *start, int levels, int W, int H, int y0, int N, double step, double s, int want) { PIXEL \
  o[p] = skip_px<T>(Z, L, J, start, levels, s, (x - W / 2 + .5) * step, (y - H / 2 + .5) * step, N, want); }
SKIP(float, fp32)
SKIP(double, fp64)
SKIP(dd, df64)
#include "lorenz.h"
#define LORENZ(T, NAME) \
extern "C" __global__ void lorenz_##NAME(T *o, int W, int H, double r0, double dr, double s0, double ds, double h, double nudge, int steps, int measure, int begin) { \
  int i = blockIdx.x * 256 + threadIdx.x, n = W * H; if (i >= n) return; T q[7]; \
  if (begin) { make(q[0], 1 + nudge); make(q[1], 1); make(q[2], 1); make(q[3], 1); make(q[4], 0); make(q[5], 0); make(q[6], 0); } \
  else for (int k = 0; k < 7; k++) q[k] = o[k * n + i]; \
  lorenz_px<T>(q, s0 + (i / W) * ds, r0 + (i % W) * dr, steps, measure, h); \
  for (int k = 0; k < 7; k++) o[k * n + i] = q[k]; }
LORENZ(float, fp32)
LORENZ(double, fp64)
LORENZ(dd, df64)
