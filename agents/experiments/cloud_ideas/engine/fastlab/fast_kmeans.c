/* The rounds of k-means with exactly the sums that numpy makes (order of the additions included), so that every bit is the same. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline __attribute__((always_inline)) double tail_sum(const double *a, int64_t n) {            /* numpy's pairwise sum, up to 128 numbers */
    if (n < 8) { double r = 0; for (int64_t i = 0; i < n; i++) r += a[i]; return r; }
    double r[8];
    int64_t i;
    for (int j = 0; j < 8; j++) r[j] = a[j];
    for (i = 8; i < n - (n % 8); i += 8) for (int j = 0; j < 8; j++) r[j] += a[i + j];
    double s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) s += a[i];
    return s;
}
static double pair_sum(const double *a, int64_t n) {
    if (n <= 128) return tail_sum(a, n);
    int64_t h = n / 2; h -= h % 8;
    return pair_sum(a, h) + pair_sum(a + h, n - h);
}
static inline __attribute__((always_inline)) double sq(const double *u, const double *c, int64_t p) {
    double e[128];
    for (int64_t q = 0; q < p; q++) { double d = u[q] - c[q]; e[q] = d * d; }
    return tail_sum(e, p);
}
void nearer(const double *U, int64_t n, int64_t p, const double *c, double *d) {                      /* d = min(d, squared distance to c) */
    for (int64_t i = 0; i < n; i++) { double s = sq(U + i * p, c, p); if (s < d[i]) d[i] = s; }
}
double rounds_(const double *U, int64_t n, int64_t p, double *C, int64_t k, int64_t rounds, int64_t *lab) {
    int64_t *new = malloc(8 * n), *count = malloc(8 * k);
    double *M = malloc(8 * k * p), *e = malloc(8 * n * p);
    for (int64_t r = 0; r < rounds; r++) {
        for (int64_t i = 0; i < n; i++) {
            double best = sq(U + i * p, C, p); int64_t b = 0;
            for (int64_t j = 1; j < k; j++) { double s = sq(U + i * p, C + j * p, p); if (s < best) { best = s; b = j; } }
            new[i] = b;
        }
        if (r && !memcmp(new, lab, 8 * n)) break;
        memcpy(lab, new, 8 * n);
        memset(M, 0, 8 * k * p); memset(count, 0, 8 * k);
        for (int64_t i = 0; i < n; i++) { double *m = M + lab[i] * p; count[lab[i]]++; for (int64_t q = 0; q < p; q++) m[q] += U[i * p + q]; }
        for (int64_t j = 0; j < k; j++) if (count[j]) for (int64_t q = 0; q < p; q++) C[j * p + q] = M[j * p + q] / (double)count[j];
    }
    for (int64_t i = 0; i < n; i++) for (int64_t q = 0; q < p; q++) { double d = U[i * p + q] - C[lab[i] * p + q]; e[i * p + q] = d * d; }
    double cost = pair_sum(e, n * p);
    free(new); free(count); free(M); free(e);
    return cost;
}
