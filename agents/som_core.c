/* som_core: compiled training loops for som_lab.py and movement_lab.py.
 *
 * som_steps() is the loop of som_lab.train_som. It does the same arithmetic in the same
 * order as the NumPy version, so the weights come out bit for bit the same
 * (tests/test_som_core.py). Three details matter for that:
 *   - Python's s ** 2 calls pow(s, 2.0), which rounds differently from s * s in about one
 *     step in a thousand. gcc replaces pow(s, 2.0) by s * s on its own, so the exponent is
 *     volatile in som_schedule() to force the real call.
 *   - The neighbourhood factors are not computed here: Python passes a table made with
 *     numpy.exp, because the C library's exp can differ from NumPy's in the last bit.
 *   - -ffp-contract=off forbids fused multiply-add, which would round differently.
 *
 * som_robust() is the online SOM of kohonen and novel_SOM on the schedule of Patrikei et
 * al. (2026), with a Euclidean or Manhattan winner and an optional clipped pull. It gives
 * the same maps as the R/C++ code of movement_classification_v2026.
 *
 * Both store the weights feature by feature (all nodes of feature 0, then feature 1, ...)
 * so the compiler can treat many nodes per instruction.
 *
 * Built by som_core.py: gcc -O3 -march=native -ffp-contract=off -shared -fPIC som_core.c -lm
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/* alpha(t) and sigma(t)^2 of som_lab.schedule, with the pow() that Python's ** uses */
void som_schedule(int64_t steps, double a0, double a1, double s0, double s1,
                  double *alpha, double *sigma2) {
    double ra = a1 / a0, rs = s1 / s0;
    volatile double two = 2.0;
    for (int64_t t = 0; t < steps; t++) {
        double f = steps > 1 ? (double)t / (double)(steps - 1) : 0.0;
        alpha[t] = a0 * pow(ra, f);
        sigma2[t] = pow(s0 * pow(rs, f), two);
    }
}

/* Squared distance of x to every node. NumPy adds the p squares of a row in a fixed
 * order: one after the other for p < 8, eight running sums for 8 <= p <= 128. */
static void dist2(const double *restrict V, const double *restrict x, int64_t k, int64_t p,
                  double *restrict d, double *restrict r) {
    if (p < 8) {
        for (int64_t j = 0; j < k; j++) { double e = V[j] - x[0]; d[j] = e * e; }
        for (int64_t i = 1; i < p; i++) {
            const double *restrict v = V + i * k;
            const double xi = x[i];
            for (int64_t j = 0; j < k; j++) { double e = v[j] - xi; d[j] += e * e; }
        }
        return;
    }
    int64_t full = p - (p % 8);
    for (int64_t m = 0; m < 8; m++) {
        double *restrict rm = r + m * k;
        const double *restrict v = V + m * k;
        const double xm = x[m];
        for (int64_t j = 0; j < k; j++) { double e = v[j] - xm; rm[j] = e * e; }
        for (int64_t i = m + 8; i < full; i += 8) {
            const double *restrict q = V + i * k;
            const double xi = x[i];
            for (int64_t j = 0; j < k; j++) { double e = q[j] - xi; rm[j] += e * e; }
        }
    }
    for (int64_t j = 0; j < k; j++)
        d[j] = ((r[j] + r[k + j]) + (r[2 * k + j] + r[3 * k + j]))
             + ((r[4 * k + j] + r[5 * k + j]) + (r[6 * k + j] + r[7 * k + j]));
    for (int64_t i = full; i < p; i++) {
        const double *restrict v = V + i * k;
        const double xi = x[i];
        for (int64_t j = 0; j < k; j++) { double e = v[j] - xi; d[j] += e * e; }
    }
}

static double *columns(const double *W, int64_t k, int64_t p) {
    double *V = malloc(sizeof(double) * (size_t)(k * p));
    if (V) for (int64_t j = 0; j < k; j++) for (int64_t i = 0; i < p; i++) V[i * k + j] = W[j * p + i];
    return V;
}

static void back(const double *V, double *W, int64_t k, int64_t p) {
    for (int64_t j = 0; j < k; j++) for (int64_t i = 0; i < p; i++) W[j * p + i] = V[i * k + j];
}

/* A block of training steps of som_lab.train_som.
 *   X (n x p) samples; W (k x p) weights, changed in place; idx (steps) sample of each step
 *   alpha (steps); table (steps x u): exp(-g / (2 sigma^2)) for the u different squared grid
 *   distances g; which (k x k): which of the u distances lies between two nodes
 *   bmus (steps): written, the winner of each step (ties: the first node, like numpy.argmin)
 * Returns 0, or 1 if there was no memory. */
int som_steps(const double *X, double *W, int64_t k, int64_t p, const int64_t *idx, int64_t steps,
              const double *alpha, const double *table, int64_t u, const int32_t *which,
              int64_t *bmus) {
    double *V = columns(W, k, p), *d = malloc(sizeof(double) * (size_t)(k * 10));
    if (!V || !d) { free(V); free(d); return 1; }
    double *c = d + k, *r = d + 2 * k;
    for (int64_t t = 0; t < steps; t++) {
        const double *x = X + idx[t] * p;
        dist2(V, x, k, p, d, r);
        int64_t best = 0;
        for (int64_t j = 1; j < k; j++) if (d[j] < d[best]) best = j;
        bmus[t] = best;
        const double *h = table + t * u, a = alpha[t];
        const int32_t *wh = which + best * k;
        for (int64_t j = 0; j < k; j++) c[j] = a * h[wh[j]];
        for (int64_t i = 0; i < p; i++) {
            double *restrict v = V + i * k;
            const double xi = x[i];
            for (int64_t j = 0; j < k; j++) v[j] += c[j] * (xi - v[j]);
        }
    }
    back(V, W, k, p);
    free(V); free(d);
    return 0;
}

/* The article's schedule: step s of S has f = s / S, alpha = a0 - (a0 - a1) f, radius
 * r0 (1 - f), used as 0.5 below 1; bubble neighbourhood (every node within the radius
 * moves by the full step).
 *   dist (k x k): distances between the nodes on the lattice; pick (S): sample of each step
 *   metric: 0 Euclid, 1 Manhattan (only the choice of the winner changes)
 *   clip > 0: every component of the pull x - w is limited to [-clip, clip] */
#ifdef __AVX512F__
#include <immintrin.h>
#include <string.h>
/* The same arithmetic in the same order as below, 8 nodes per instruction, the running sums kept in registers, and
 * nodes that do not move are not touched. nb: blocks of 8 nodes, known when the function is compiled. */
static inline __attribute__((always_inline)) void robust_loop(const int nb, const double *X, double *V, int64_t K8, int64_t p, const double *G,
                                                              const int32_t *pick, int64_t S, double a0, double a1, double r0, int metric, double clip) {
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
    }
}

static int robust_fast(const double *X, double *W, int64_t k, int64_t p, const double *dist, const int32_t *pick, int64_t S, double a0, double a1, double r0,
                       int metric, double clip) {
    const int nb = (int)((k + 7) / 8);
    const int64_t K8 = 8 * nb;
    double *V = aligned_alloc(64, sizeof(double) * (size_t)(K8 * p)), *G = aligned_alloc(64, sizeof(double) * (size_t)(K8 * k));
    if (!V || !G) { free(V); free(G); return 1; }
    for (int64_t i = 0; i < p; i++) for (int64_t j = 0; j < K8; j++) V[i * K8 + j] = j < k ? W[j * p + i] : 1e200;           /* never the winner */
    for (int64_t b = 0; b < k; b++) for (int64_t j = 0; j < K8; j++) G[b * K8 + j] = j < k ? dist[b * k + j] : 1e200;          /* never moves */
    switch (nb) {
        case 1: robust_loop(1, X, V, K8, p, G, pick, S, a0, a1, r0, metric, clip); break;
        case 2: robust_loop(2, X, V, K8, p, G, pick, S, a0, a1, r0, metric, clip); break;
        case 3: robust_loop(3, X, V, K8, p, G, pick, S, a0, a1, r0, metric, clip); break;
        case 4: robust_loop(4, X, V, K8, p, G, pick, S, a0, a1, r0, metric, clip); break;
        case 5: robust_loop(5, X, V, K8, p, G, pick, S, a0, a1, r0, metric, clip); break;
        case 6: robust_loop(6, X, V, K8, p, G, pick, S, a0, a1, r0, metric, clip); break;
        case 7: robust_loop(7, X, V, K8, p, G, pick, S, a0, a1, r0, metric, clip); break;
        default: robust_loop(8, X, V, K8, p, G, pick, S, a0, a1, r0, metric, clip);
    }
    for (int64_t j = 0; j < k; j++) for (int64_t i = 0; i < p; i++) W[j * p + i] = V[i * K8 + j];
    free(V); free(G);
    return 0;
}
#endif

int som_robust(const double *X, double *W, int64_t k, int64_t p, const double *dist,
               const int32_t *pick, int64_t S, double a0, double a1, double r0,
               int metric, double clip) {
#ifdef __AVX512F__
    if (k <= 64) return robust_fast(X, W, k, p, dist, pick, S, a0, a1, r0, metric, clip);
#endif
    double *V = columns(W, k, p), *d = malloc(sizeof(double) * (size_t)k);
    if (!V || !d) { free(V); free(d); return 1; }
    for (int64_t s = 0; s < S; s++) {
        double f = (double)s / (double)S, r = r0 * (1 - f), a = a0 - (a0 - a1) * f;
        if (r < 1) r = 0.5;
        const double *x = X + (int64_t)pick[s] * p;
        for (int64_t j = 0; j < k; j++) d[j] = 0;
        for (int64_t i = 0; i < p; i++) {
            const double *restrict v = V + i * k;
            const double xi = x[i];
            if (metric) for (int64_t j = 0; j < k; j++) d[j] += fabs(xi - v[j]);
            else for (int64_t j = 0; j < k; j++) { double e = xi - v[j]; d[j] += e * e; }
        }
        int64_t b = 0;
        for (int64_t j = 1; j < k; j++) if (d[j] < d[b]) b = j;
        const double *g = dist + b * k;
        for (int64_t j = 0; j < k; j++) d[j] = g[j] <= r ? a : 0.0;          /* step of each node */
        for (int64_t i = 0; i < p; i++) {
            double *restrict v = V + i * k;
            const double xi = x[i];
            if (clip > 0) for (int64_t j = 0; j < k; j++) {
                double e = xi - v[j];
                e = e > clip ? clip : (e < -clip ? -clip : e);
                v[j] += d[j] * e;
            }
            else for (int64_t j = 0; j < k; j++) v[j] += d[j] * (xi - v[j]);
        }
    }
    back(V, W, k, p);
    free(V); free(d);
    return 0;
}
