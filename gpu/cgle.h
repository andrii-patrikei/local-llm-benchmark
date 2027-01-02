// Complex Ginzburg-Landau equation on a periodic grid: A_t = A + (1 + 2i) lap(A) - (1 - i) |A|^2 A
// The same source for fp32, fp64, double floats and "fp256" (four fp64 as one number, 212 bits, about 63 digits), on card and processor.
#pragma once
#include "skip.h"
#ifdef __CUDA_ARCH__
#define ADDD(a, b) __dadd_rn(a, b)
#define MULD(a, b) __dmul_rn(a, b)
#define FMAD(a, b, c) __fma_rn(a, b, c)
#else
#define ADDD(a, b) ((a) + (b))
#define MULD(a, b) ((a) * (b))
template <class D> HD D FMAD(D a, D b, D c);
template <> inline double FMAD(double a, double b, double c) { return __builtin_fma(a, b, c); }
#endif
template <class D> struct quad { D v[4]; };
template <class D> HD void tsum(D &a, D &b) { D s = ADDD(a, b), t = ADDD(s, -a), e = ADDD(ADDD(a, -ADDD(s, -t)), ADDD(b, -t)); a = s; b = e; }   // a + b exactly
template <class D> HD void tsum3(D &a, D &b, D &c) { D t = b; D x = a; tsum(x, t); D y = c; tsum(y, x); a = y; tsum(t, x); b = t; c = x; }
template <class D> HD void tmul(D a, D b, D &p, D &e) { p = MULD(a, b); e = FMAD(a, b, -p); }
template <class D> HD quad<D> tidy(D a, D b, D c, D d, D e) {
  tsum(d, e); tsum(c, d); tsum(b, c); tsum(a, b); tsum(d, e); tsum(c, d); tsum(b, c); tsum(d, e); tsum(c, d);
  return {{a, b, c, ADDD(d, e)}};
}
template <class D> HD quad<D> add(quad<D> a, quad<D> b) {
  D s0 = a.v[0], t0 = b.v[0], s1 = a.v[1], t1 = b.v[1], s2 = a.v[2], t2 = b.v[2], s3 = a.v[3], t3 = b.v[3];
  tsum(s0, t0); tsum(s1, t1); tsum(s2, t2); tsum(s3, t3);
  tsum(s1, t0); tsum3(s2, t1, t0); D x = t1; tsum(s3, x); tsum(s3, t2);
  return tidy(s0, s1, s2, s3, ADDD(ADDD(t0, x), ADDD(t2, t3)));
}
template <class D> HD quad<D> mul(quad<D> a, quad<D> b) {
  const D *A = a.v, *B = b.v; D p0, q0, p1, q1, p2, q2, p3, q3, p4, q4, p5, q5;
  tmul(A[0], B[0], p0, q0); tmul(A[0], B[1], p1, q1); tmul(A[1], B[0], p2, q2); tmul(A[0], B[2], p3, q3); tmul(A[1], B[1], p4, q4); tmul(A[2], B[0], p5, q5);
  tsum3(p1, p2, q0); tsum3(p2, q1, q2); tsum3(p3, p4, p5);
  D s0 = p2, t0 = p3; tsum(s0, t0); D s1 = q1, t1 = p4; tsum(s1, t1); D s2 = ADDD(q2, p5); tsum(s1, t0); s2 = ADDD(s2, ADDD(t0, t1));
  D r = ADDD(ADDD(MULD(A[0], B[3]), MULD(A[1], B[2])), ADDD(MULD(A[2], B[1]), MULD(A[3], B[0]))); r = ADDD(r, ADDD(ADDD(q0, q3), ADDD(q4, q5))); tsum(s1, r);
  return tidy(p0, p1, s0, s1, ADDD(s2, r));
}
template <class D> HD quad<D> neg(quad<D> a) { return {{-a.v[0], -a.v[1], -a.v[2], -a.v[3]}}; }
template <class D> HD quad<D> times(quad<D> a, double s) { return {{a.v[0] * s, a.v[1] * s, a.v[2] * s, a.v[3] * s}}; }
template <class D> HD void third(quad<D> &r, D one) { r.v[0] = one * (1.0 / 3); r.v[1] = r.v[0] * 0x1p-54; r.v[2] = r.v[1] * 0x1p-54; r.v[3] = r.v[2] * 0x1p-54; }
HD void third(dd &r, float) { make(r, 1.0 / 3); }
HD void third(float &r, float) { r = 1.0f / 3; }
HD void third(double &r, double) { r = 1.0 / 3; }
template <class D> HD void whole(quad<D> &r, D v) { D z = v - v; r.v[0] = v; r.v[1] = z; r.v[2] = z; r.v[3] = z; }
HD void whole(dd &r, float v) { r.h = v; r.l = 0; }
HD void whole(float &r, float v) { r = v; }
HD void whole(double &r, double v) { r = v; }
// new value of one point: u0 + c * slope(u). x, y: real and imaginary part; the 4 neighbours are already added up. Distance of the points 1/2, so 1/dx^2 = 4
template <class T, class S> HD void point(T x0, T y0, T x, T y, T nx, T ny, T c, T &ox, T &oy) {
  T lx = times(add(nx, neg(times(x, S(4)))), S(4)), ly = times(add(ny, neg(times(y, S(4)))), S(4));
  T q = add(mul(x, x), mul(y, y)), p = add(x, y), r = add(y, neg(x));
  T fx = add(add(x, lx), neg(add(times(ly, S(2)), mul(q, p)))), fy = add(add(y, ly), add(times(lx, S(2)), neg(mul(q, r))));
  ox = add(x0, mul(c, fx)); oy = add(y0, mul(c, fy));
}
