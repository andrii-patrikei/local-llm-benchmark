// The maths of one pixel, the same source for the card and (only for checking) the processor.
#pragma once
#ifdef __CUDACC__
#define HD __host__ __device__ inline
#else
#define HD inline
#endif
// Plain: z = z*z + c
template <class T> HD int direct_px(T cr, T ci, int N) {
  T x = 0, y = 0;
  for (int n = 1; n <= N; n++) {
    T t = x * x - y * y + cr; y = 2 * x * y + ci; x = t;
    if (x * x + y * y > T(4)) return n;
  }
  return N;
}
// Perturbation: one exact path Z, each pixel only follows its small difference d. Starts again at Z[0] when d gets bigger than z.
template <class T> HD int perturb_px(const T *Z, int L, T cr, T ci, int N) {
  T a = 0, b = 0; int m = 0;
  for (int n = 1; n <= N; n++) {
    T X = Z[2 * m], Y = Z[2 * m + 1];
    T t = 2 * (X * a - Y * b) + (a * a - b * b) + cr;
    b = 2 * (X * b + Y * a) + 2 * a * b + ci; a = t; m++;
    T x = Z[2 * m] + a, y = Z[2 * m + 1] + b, r = x * x + y * y;
    if (r > T(4)) return n;
    if (r < a * a + b * b || m == L - 1) { a = x; b = y; m = 0; }
  }
  return N;
}
// The same sums for a given number of steps, but without reading the path: shows the price of pure arithmetic.
template <class T> HD int replay_px(T X, T Y, T cr, T ci, int steps) {
  T a = 0, b = 0; int m = 0;
  for (int n = 1; n <= steps; n++) {
    T t = 2 * (X * a - Y * b) + (a * a - b * b) + cr;
    b = 2 * (X * b + Y * a) + 2 * a * b + ci; a = t; m++;
    T x = X + a, y = Y + b, r = x * x + y * y;
    if (r > T(1e30)) return -n;
    if (r < a * a + b * b) { a = x; b = y; m = 0; }
  }
  return m + (a > b);
}
