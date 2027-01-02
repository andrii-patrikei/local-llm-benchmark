// Perturbation with step skipping (bilinear approximation) and with double floats. Same source for card and processor.
#pragma once
#include <math.h>
#include "pixel.h"
#ifdef __CUDA_ARCH__
#define FADD(a, b) __fadd_rn(a, b)      // never joined with a multiplication by the compiler, the error sums need that
#define FMUL(a, b) __fmul_rn(a, b)
#define FMA(a, b, c) __fmaf_rn(a, b, c)
#else
#define FADD(a, b) ((a) + (b))
#define FMUL(a, b) ((a) * (b))
#define FMA(a, b, c) fmaf(a, b, c)
#endif
struct dd { float h, l; };              // value = h + l, about 14 digits
HD dd fast(float a, float b) { float s = FADD(a, b); return {s, FADD(b, -FADD(s, -a))}; }
HD dd add(dd a, dd b) {
  float s = FADD(a.h, b.h), v = FADD(s, -a.h), e = FADD(FADD(a.h, -FADD(s, -v)), FADD(b.h, -v));
  return fast(s, FADD(e, FADD(a.l, b.l)));
}
HD dd mul(dd a, dd b) { float p = FMUL(a.h, b.h), e = FMA(a.h, b.h, -p); return fast(p, FMA(a.h, b.l, FMA(a.l, b.h, e))); }
HD dd neg(dd a) { return {-a.h, -a.l}; }
HD dd times(dd a, float s) { return {a.h * s, a.l * s}; }          // s is a power of two
HD float top(dd a) { return a.h; }
HD void make(dd &r, double v) { r.h = float(v); r.l = float(v - double(r.h)); }
template <class T> HD T add(T a, T b) { return a + b; }
template <class T> HD T mul(T a, T b) { return a * b; }
template <class T> HD T neg(T a) { return -a; }
template <class T> HD T times(T a, T s) { return a * s; }
template <class T, class S> HD T times(T a, S s) { return a * s; }          // a vector times one number
HD float top(float a) { return a; }
HD double top(double a) { return a; }
HD void make(float &r, double v) { r = float(v); }
HD void make(double &r, double v) { r = v; }
template <class T> struct Plain { typedef T S; };
template <> struct Plain<dd> { typedef float S; };
// One entry jumps over 2^level steps: d -> A d + B c, allowed while |d|^2 < r2
template <class T> struct Jump { T ar, ai, br, bi; typename Plain<T>::S r2, pad; };
HD int zeros(int k) {
#ifdef __CUDA_ARCH__
  return __ffs(k) - 1;
#else
  return __builtin_ctz(k);
#endif
}
// d is kept as d / s, so that tiny differences do not fall out of the range of a float. s is a power of two.
// start[level] is the place of a level in the table, levels below 2 are not used, levels = 0 means no skipping.
template <class T> HD int skip_px(const T *Z, int L, const Jump<T> *J, const int *start, int levels, double s_, double cr, double ci, int N, int want) {
  typedef typename Plain<T>::S S;
  const S s = S(s_), is = S(1 / s_);
  T a, b, c, d, zero; make(zero, 0); a = b = zero; make(c, cr / s_); make(d, ci / s_);
  int m = 0, n = 0, rounds = 0;
  while (n < N) {
    rounds++;
    const Jump<T> *j = 0; int got = 0;
    if (levels && m) {
      S q = top(a) * top(a) + top(b) * top(b);
      int k = m - 1, most = k ? zeros(k) : levels - 1; if (most > levels - 1) most = levels - 1;
      for (int l = 2; l <= most; l++) {
        int e = k >> l; if (start[l] + e >= start[l + 1]) break;
        const Jump<T> *t = J + start[l] + e;
        if (!(q < t->r2) || n + (1 << l) > N) break;
        j = t; got = 1 << l;
      }
    }
    if (j) {
      T A = j->ar, B = j->ai, C = j->br, D = j->bi;
      T t = add(add(mul(A, a), neg(mul(B, b))), add(mul(C, c), neg(mul(D, d))));
      b = add(add(mul(A, b), mul(B, a)), add(mul(C, d), mul(D, c))); a = t; m += got; n += got;
    } else {
      T X = Z[2 * m], Y = Z[2 * m + 1], u = add(times(X, S(2)), times(a, s)), w = add(times(Y, S(2)), times(b, s));
      T t = add(add(mul(u, a), neg(mul(w, b))), c); b = add(add(mul(u, b), mul(w, a)), d); a = t; m++; n++;
    }
    T x = add(Z[2 * m], times(a, s)), y = add(Z[2 * m + 1], times(b, s));
    S xh = top(x), yh = top(y), r = xh * xh + yh * yh, ah = top(a) * s, bh = top(b) * s;
    if (r > S(4)) break;
    if (r < ah * ah + bh * bh || m >= L - 1) { a = times(x, is); b = times(y, is); m = 0; }
  }
  return want ? rounds : n;
}
