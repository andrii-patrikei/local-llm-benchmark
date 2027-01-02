// cpu orbit.bin W H N step cr ci out_prefix threads   AVX-512: 8 doubles or 16 floats at once
// 0x8040: numbers near 1e-40 count as zero, else they are very slow on a processor
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <immintrin.h>
#include <omp.h>
struct D { typedef double T; typedef __m512d V; typedef __mmask8 M; static const int n = 8; };
struct F { typedef float T; typedef __m512 V; typedef __mmask16 M; static const int n = 16; };
static inline __m512d set(D, double a) { return _mm512_set1_pd(a); }
static inline __m512 set(F, float a) { return _mm512_set1_ps(a); }
static inline __m512d load(D, const double *p) { return _mm512_loadu_pd(p); }
static inline __m512 load(F, const float *p) { return _mm512_loadu_ps(p); }
static inline __m512d add(__m512d a, __m512d b) { return _mm512_add_pd(a, b); }
static inline __m512 add(__m512 a, __m512 b) { return _mm512_add_ps(a, b); }
static inline __m512d mul(__m512d a, __m512d b) { return _mm512_mul_pd(a, b); }
static inline __m512 mul(__m512 a, __m512 b) { return _mm512_mul_ps(a, b); }
static inline __m512d fma(__m512d a, __m512d b, __m512d c) { return _mm512_fmadd_pd(a, b, c); }
static inline __m512 fma(__m512 a, __m512 b, __m512 c) { return _mm512_fmadd_ps(a, b, c); }
static inline __m512d fnma(__m512d a, __m512d b, __m512d c) { return _mm512_fnmadd_pd(a, b, c); }
static inline __m512 fnma(__m512 a, __m512 b, __m512 c) { return _mm512_fnmadd_ps(a, b, c); }
static inline __mmask8 gt(__m512d a, __m512d b) { return _mm512_cmp_pd_mask(a, b, _CMP_GT_OQ); }
static inline __mmask16 gt(__m512 a, __m512 b) { return _mm512_cmp_ps_mask(a, b, _CMP_GT_OQ); }
static inline __m512d pick(__mmask8 k, __m512d a, __m512d b) { return _mm512_mask_blend_pd(k, a, b); }
static inline __m512 pick(__mmask16 k, __m512 a, __m512 b) { return _mm512_mask_blend_ps(k, a, b); }
static inline __m512d get(const double *p, __m512i m) { return _mm512_i32gather_pd(_mm512_castsi512_si256(m), p, 8); }
static inline __m512 get(const float *p, __m512i m) { return _mm512_i32gather_ps(m, p, 4); }
template <class K> void direct(const typename K::T *cr, typename K::T ci, int N, int *o) {
  typedef typename K::V V; K k; V c = load(k, cr), d = set(k, ci), x = set(k, 0), y = x, four = set(k, 4);
  unsigned live = (1u << K::n) - 1; for (int i = 0; i < K::n; i++) o[i] = N;
  for (int n = 1; n <= N && live; n++) {
    V xy = mul(x, y); x = fma(x, x, fnma(y, y, c)); y = add(add(xy, xy), d);
    unsigned e = gt(fma(x, x, mul(y, y)), four) & live; live &= ~e;
    for (; e; e &= e - 1) o[__builtin_ctz(e)] = n;
  }
}
template <class K> void perturb(const typename K::T *ZX, const typename K::T *ZY, int L, const typename K::T *cr, typename K::T ci, int N, int *o) {
  typedef typename K::V V; K k; V c = load(k, cr), d = set(k, ci), a = set(k, 0), b = a, X = a, Y = a, four = set(k, 4);
  __m512i m = _mm512_setzero_si512(), one = _mm512_set1_epi32(1), last = _mm512_set1_epi32(L - 1);
  unsigned all = (1u << K::n) - 1, live = all; for (int i = 0; i < K::n; i++) o[i] = N;
  for (int n = 1; n <= N && live; n++) {
    V u = add(add(X, X), a), w = add(add(Y, Y), b);           // (2Z + d) * d + c
    V t = fma(u, a, fnma(w, b, c)); b = fma(u, b, fma(w, a, d)); a = t;
    m = _mm512_add_epi32(m, one); X = get(ZX, m); Y = get(ZY, m);
    V x = add(X, a), y = add(Y, b), r = fma(x, x, mul(y, y));
    unsigned e = gt(r, four) & live; live &= ~e;
    for (unsigned q = e; q; q &= q - 1) o[__builtin_ctz(q)] = n;
    unsigned z = (gt(fma(a, a, mul(b, b)), r) | _mm512_cmpeq_epi32_mask(m, last) | ~live) & all;   // finished ones stay harmless
    if (z) { a = pick(z, a, x); b = pick(z, b, y); m = _mm512_maskz_mov_epi32(__mmask16(~z), m); X = pick(z, X, set(k, 0)); Y = pick(z, Y, set(k, 0)); }
  }
}
template <class Fn> double timed(Fn f, int reps) {
  std::vector<double> t;
  for (int i = 0; i < reps; i++) { double a = omp_get_wtime(); f(); t.push_back(omp_get_wtime() - a); }
  std::sort(t.begin(), t.end()); return t[reps / 2];
}
template <class K> void run(const char *ty, const std::vector<double> &Zd, int W, int H, int N, double s, double cr, double ci, std::string out) {
  typedef typename K::T T; int L = Zd.size() / 2, W2 = (W + K::n - 1) / K::n * K::n; std::vector<T> X(L + 16), Y(L + 16), dc(W2), c(W2);
  for (int i = 0; i < L; i++) { X[i] = Zd[2 * i]; Y[i] = Zd[2 * i + 1]; }
  for (int i = 0; i < W2; i++) { dc[i] = T((i - W / 2 + .5) * s); c[i] = T(cr) + dc[i]; }
  std::vector<int> o(size_t(W2) * H), h(size_t(W) * H);
  auto put = [&](std::string name, double t) {
    long long q = 0; for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) q += h[size_t(y) * W + x] = o[size_t(y) * W2 + x];
    printf("cpu_%s_%s %.9g %lld\n", name.c_str(), ty, t, q); fflush(stdout);
    FILE *f = fopen((out + "cpu_" + name + "_" + ty).c_str(), "wb"); if (!f || fwrite(h.data(), 4, h.size(), f) != h.size()) { perror("save"); exit(1); } fclose(f);
  };
  put("direct", timed([&] {
#pragma omp parallel for schedule(dynamic, 1)
    for (int y = 0; y < H; y++) for (int x = (_mm_setcsr(_mm_getcsr() | 0x8040), 0); x < W2; x += K::n) direct<K>(&c[x], T(ci) + T((y - H / 2 + .5) * s), N, &o[size_t(y) * W2 + x]); }, 3));
  put("perturb", timed([&] {
#pragma omp parallel for schedule(dynamic, 1)
    for (int y = 0; y < H; y++) for (int x = (_mm_setcsr(_mm_getcsr() | 0x8040), 0); x < W2; x += K::n) perturb<K>(X.data(), Y.data(), L, &dc[x], T((y - H / 2 + .5) * s), N, &o[size_t(y) * W2 + x]); }, 3));
}
int main(int k, char **v) {
  if (k != 10) { fprintf(stderr, "cpu orbit.bin W H N step cr ci out_prefix threads\n"); return 2; }
  FILE *f = fopen(v[1], "rb"); if (!f) { perror(v[1]); return 1; }
  fseek(f, 0, SEEK_END); std::vector<double> Z(ftell(f) / 8); rewind(f);
  if (fread(Z.data(), 8, Z.size(), f) != Z.size()) return 1;
  fclose(f);
  int W = atoi(v[2]), H = atoi(v[3]), N = atoi(v[4]); double s = atof(v[5]), cr = atof(v[6]), ci = atof(v[7]); omp_set_num_threads(atoi(v[9]));
  run<F>("fp32", Z, W, H, N, s, cr, ci, v[8]); run<D>("fp64", Z, W, H, N, s, cr, ci, v[8]);
}
