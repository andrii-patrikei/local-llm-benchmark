#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
static inline __attribute__((always_inline)) void robust_loop(const int nb, const double *X, double *V, int64_t K8, int64_t p, const double *G,
                                                              const int32_t *pick, int64_t S, double a0, double a1, double r0, int metric, double clip, int64_t per, int64_t from, double *acc_out) {
    const __m512d up = _mm512_set1_pd(clip), low = _mm512_set1_pd(-clip);
    for (int64_t s = 0; s < S; s++) {
        double f = (double)s / (double)S, r = r0 * (1 - f), a = a0 - (a0 - a1) * f;
        if (r < 1) r = 0.5;
        const double *x = X + (int64_t)pick[s] * p;
        __m512d acc[8];
        for (int b = 0; b < nb; b++) acc[b] = _mm512_setzero_pd();
        for (int64_t i = 0; i < p; i++) {
            const double *v = V + i * K8;
            const __m512d xi = _mm512_set1_pd(x[i]);
            if (metric) for (int b = 0; b < nb; b++) acc[b] = _mm512_add_pd(acc[b], _mm512_abs_pd(_mm512_sub_pd(xi, _mm512_load_pd(v + 8 * b))));
            else for (int b = 0; b < nb; b++) { __m512d e = _mm512_sub_pd(xi, _mm512_load_pd(v + 8 * b)); acc[b] = _mm512_add_pd(acc[b], _mm512_mul_pd(e, e)); }
        }
        __m512d m = acc[0];
        for (int b = 1; b < nb; b++) m = _mm512_min_pd(m, acc[b]);
        const __m512d least = _mm512_set1_pd(_mm512_reduce_min_pd(m));
        int64_t best = 0;
        for (int b = 0; b < nb; b++) { __mmask8 q = _mm512_cmp_pd_mask(acc[b], least, _CMP_EQ_OQ); if (q) { best = 8 * b + __builtin_ctz(q); break; } }
        const double *g = G + best * K8;
        const __m512d rr = _mm512_set1_pd(r), aa = _mm512_set1_pd(a);
        for (int b = 0; b < nb; b++) {
            const __mmask8 q = _mm512_cmp_pd_mask(_mm512_load_pd(g + 8 * b), rr, _CMP_LE_OQ);
            if (!q) continue;
            for (int64_t i = 0; i < p; i++) {
                double *w = V + i * K8 + 8 * b;
                const __m512d v = _mm512_load_pd(w);
                __m512d e = _mm512_sub_pd(_mm512_set1_pd(x[i]), v);
                if (clip > 0) e = _mm512_min_pd(_mm512_max_pd(e, low), up);
                _mm512_store_pd(w, _mm512_mask_add_pd(v, q, v, _mm512_mul_pd(aa, e)));
            }
        }
        if ((s + 1) % per == 0 && (s + 1) / per - 1 >= from)                      /* the copy at the end of a pass */
            for (int64_t i = 0; i < p * K8; i++) acc_out[i] += V[i];
    }
}


int run_avg(const double *X, const double *W, int64_t k, int64_t p, const double *dist, const int32_t *pick, int64_t S, double a0, double a1, double r0, double clip,
            int64_t per, int64_t from, double *out) {
    const int64_t K8 = 8 * ((k + 7) / 8);
    double *V = aligned_alloc(64, sizeof(double) * K8 * p), *G = aligned_alloc(64, sizeof(double) * K8 * k), *acc = calloc(K8 * p, sizeof(double));
    for (int64_t i = 0; i < p; i++) for (int64_t j = 0; j < K8; j++) V[i * K8 + j] = j < k ? W[j * p + i] : 1e200;
    for (int64_t b = 0; b < k; b++) for (int64_t j = 0; j < K8; j++) G[b * K8 + j] = j < k ? dist[b * k + j] : 1e200;
    if (k != 49) return 1;
    robust_loop(7, X, V, K8, p, G, pick, S, a0, a1, r0, 1, clip, per, from, acc);
    for (int64_t j = 0; j < k; j++) for (int64_t i = 0; i < p; i++) out[j * p + i] = acc[i * K8 + j];
    free(V); free(G); free(acc);
    return 0;
}
