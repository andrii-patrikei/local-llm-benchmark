// One step (RK4) of Lorenz with a small arrow carried along, for the largest Lyapunov exponent. Works for float, double, double floats and vectors.
#pragma once
#include "skip.h"
template <class T, class S> HD T times(T a, S s) { return a * s; }          // a vector times one number
template <class T> HD T sub(T a, T b) { return add(a, neg(b)); }
template <class T> HD void slope(const T *q, T s, T r, T b, T *d) {
  T x = q[0], y = q[1], z = q[2], u = q[3], v = q[4], w = q[5], k = sub(r, z);
  d[0] = mul(s, sub(y, x));            d[1] = sub(mul(x, k), y);                                 d[2] = sub(mul(x, y), mul(b, z));
  d[3] = mul(s, sub(v, u));            d[4] = sub(sub(mul(k, u), v), mul(x, w));                 d[5] = sub(add(mul(y, u), mul(x, v)), mul(b, w));
}
template <class T, class S> HD void rk4(T *q, T s, T r, T b, T sixth, S h) {      // h is a power of two, so times() is exact
  T a[6], p[6], t[6];
  slope(q, s, r, b, a); for (int i = 0; i < 6; i++) { t[i] = a[i]; p[i] = add(q[i], times(a[i], h / 2)); }
  slope(p, s, r, b, a); for (int i = 0; i < 6; i++) { t[i] = add(t[i], times(a[i], S(2))); p[i] = add(q[i], times(a[i], h / 2)); }
  slope(p, s, r, b, a); for (int i = 0; i < 6; i++) { t[i] = add(t[i], times(a[i], S(2))); p[i] = add(q[i], times(a[i], h)); }
  slope(p, s, r, b, a); for (int i = 0; i < 6; i++) q[i] = add(q[i], times(mul(add(t[i], a[i]), sixth), h));
}
// q: x y z, arrow, sum of logarithms. Every 8 steps the arrow is made short again.
template <class T> HD void lorenz_px(T *q, double s_, double r_, int steps, int measure, double h_) {
  typedef typename Plain<T>::S S; T s, r, b, sixth, f, g; make(s, s_); make(r, r_); make(b, 8.0 / 3.0); make(sixth, 1.0 / 6.0); S h = S(h_);
  for (int n = 0; n < steps; n += 8) {
    for (int i = 0; i < 8; i++) rk4(q, s, r, b, sixth, h);
    S u = top(q[3]), v = top(q[4]), w = top(q[5]), k = S(1) / sqrt(u * u + v * v + w * w);
    make(f, k); for (int i = 3; i < 6; i++) q[i] = mul(q[i], f);
    if (measure) { make(g, -log(k)); q[6] = add(q[6], g); }
  }
}
