// The right answers of the five tasks, first way. g++ -O2 -march=native -std=c++17 -pthread key1.cpp -o key1 && ./key1 <task>
#include <algorithm>
#include <array>
#include <mutex>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <string>
#include <thread>
#include <vector>
using namespace std;
typedef long long ll; typedef long double ld; typedef complex<ld> C; typedef uint64_t u64;
static uint32_t h(u64 a) { a *= 11400714819323198485ULL; a = (a ^ (a >> 30)) * 13787848793156543929ULL; a = (a ^ (a >> 27)) * 10723151780598845931ULL; a ^= a >> 31; return a >> 32; }
template <class F> void parallel(int n, F f) { vector<thread> T; atomic<int> next{0}; int k = max(1u, thread::hardware_concurrency()); for (int t = 0; t < k; t++) T.emplace_back([&] { for (int i; (i = next++) < n;) f(i); }); for (auto& t : T) t.join(); }

// ---- centres: Ehrlich-Aberth on z(15) = 0 as a polynomial of degree 2^14, roots of smaller periods taken out at the end
void centres() {
    const int P = 15, D = 1 << (P - 1);
    vector<complex<double>> z(D), step(D);
    for (int i = 0; i < D; i++) z[i] = polar(1.0, 2 * M_PI * (i + 0.37) / D) * 1.2 - 0.4;
    for (int it = 0; it < 3000; it++) {
        atomic<int> moving{0};
        parallel(256, [&](int b) {
            for (int i = b * (D / 256); i < (b + 1) * (D / 256); i++) {
                complex<double> c = z[i], q = c, d = 1, n;                 // n = q/d as a growing pair, kept in range
                bool big = false; complex<double> newton;
                for (int k = 1; k < P; k++) { d = 2.0 * q * d + 1.0; q = q * q + c; if (norm(q) > 1e60) { big = true; newton = q / d; for (int m = k + 1; m < P; m++) newton /= 2; break; } }
                if (!big) newton = q / d;
                double sr = 0, si = 0;
                for (int j = 0; j < D; j++) if (j != i) { double x = c.real() - z[j].real(), y = c.imag() - z[j].imag(), r = 1 / (x * x + y * y + 1e-300); sr += x * r; si -= y * r; }
                step[i] = newton / (1.0 - newton * complex<double>(sr, si));
                if (abs(step[i]) > 1e-9) moving++;
            }
        });
        for (int i = 0; i < D; i++) z[i] -= step[i];
        if (it % 50 == 0) fprintf(stderr, "%d %d\n", it, (int)moving);
        if (!moving) break;
    }
    vector<C> r;
    for (auto w : z) {
        C c(w.real(), w.imag());
        for (int t = 0; t < 6; t++) { C q = c, d = 1; for (int k = 1; k < P; k++) { d = 2.0L * q * d + 1.0L; q = q * q + c; } c -= q / d; }
        C q = c; bool small = abs(c) < 1e-12L; for (int k = 1; k < P; k++) { if (k == 3 || k == 5 || k == 1) small |= abs(q) < 1e-11L; q = q * q + c; }
        if (!small) r.push_back(c);
    }
    sort(r.begin(), r.end(), [](C a, C b) { return a.real() < b.real(); });
    ld best = 9, sum = 0; ll real_ = 0, left = 0, twins = 0; C s2 = 0;
    for (size_t i = 0; i < r.size(); i++) {
        sum += abs(r[i]); real_ += fabsl(r[i].imag()) < 1e-13L; left += r[i].real() < -1.3L; s2 += r[i];
        for (size_t j = i + 1; j < r.size() && r[j].real() - r[i].real() < best; j++) { ld d = abs(r[i] - r[j]); if (d < 1e-13L) twins++; best = min(best, d); }
    }
    ll sat = 0; int N[16] = {0, 1, 1, 3, 6, 15}; sat = 8 * N[1] + 4 * N[3] + 2 * N[5];
    fprintf(stderr, "twins %lld, sum of c %.12Lf %.3Lg\n", twins, s2.real(), s2.imag());
    printf("{\"count\": %zu, \"real\": %lld, \"left\": %lld, \"cardioids\": %lld, \"closest\": %.12Lg, \"sum_abs\": %.15Lg}\n", r.size(), real_, left, (ll)r.size() - sat, best, sum);
}

// ---- orbits: Biham and Wenzel, one relaxation for every word of signs, then Newton
void orbits() {
    const ld a = 1.4L, b = 0.3L; vector<ll> n; ld strong = 0, weak = 1e99L, leftm = 9; ll pts = 0;
    for (int p = 1; p <= 16; p++) {
        vector<vector<ld>> found; mutex* none = nullptr; (void)none;
        vector<vector<ld>> got(1u << p);
        parallel(1 << p, [&](int w) {
            for (int t = 1; t < p; t++) { int r = ((w << t) | (w >> (p - t))) & ((1 << p) - 1); if (r < w) return; }
            vector<double> x(p, 0.0), y(p); double dt = 0.05;               // X' = s (1 - a X^2 + b X(-1) - X(+1)), here with x(n+1) = 1 - a x(n)^2 + b x(n-1)
            for (int k = 0; k < p; k++) x[k] = (w >> k & 1) ? 0.7 : -0.7;
            bool ok = false;
            for (int it = 0; it < 60000; it++) {
                double move = 0;
                for (int k = 0; k < p; k++) { double f = 1 - 1.4 * x[k] * x[k] + 0.3 * x[(k + p - 1) % p] - x[(k + 1) % p]; y[k] = x[k] + dt * ((w >> k & 1) ? f : -f); move = max(move, fabs(f)); }
                x = y; if (move > 50) return; if (move < 1e-10) { ok = true; break; }
            }
            if (!ok) return;
            vector<ld> X(x.begin(), x.end());
            got[w] = X;
        });
        for (auto& X : got) if (!X.empty()) {
            bool shorter = false;
            for (int d = 1; d < p; d++) if (p % d == 0) { bool same = true; for (int k = 0; k < p; k++) same &= fabsl(X[k] - X[(k + d) % p]) < 1e-6L; shorter |= same; }
            if (shorter) continue;
            // Newton for the cyclic system with a full matrix
            for (int t = 0; t < 4; t++) {
                vector<vector<ld>> M(p, vector<ld>(p + 1, 0));
                for (int k = 0; k < p; k++) { M[k][k] += -2 * a * X[k]; M[k][(k + p - 1) % p] += b; M[k][(k + 1) % p] -= 1; M[k][p] = -(1 - a * X[k] * X[k] + b * X[(k + p - 1) % p] - X[(k + 1) % p]); }
                for (int c = 0; c < p; c++) { int q = c; for (int r = c; r < p; r++) if (fabsl(M[r][c]) > fabsl(M[q][c])) q = r; swap(M[c], M[q]); for (int r = 0; r < p; r++) if (r != c) { ld f = M[r][c] / M[c][c]; for (int k = c; k <= p; k++) M[r][k] -= f * M[c][k]; } }
                for (int k = 0; k < p; k++) X[k] += M[k][p] / M[k][k];
            }
            found.push_back(X);
        }
        // the same orbit from two words?
        vector<vector<ld>> uni;
        for (auto& X : found) { int at = min_element(X.begin(), X.end()) - X.begin(); rotate(X.begin(), X.begin() + at, X.end()); bool old = false; for (auto& U : uni) { bool s = true; for (int k = 0; k < p; k++) s &= fabsl(U[k] - X[k]) < 1e-9L; old |= s; } if (!old) uni.push_back(X); }
        n.push_back(uni.size()); pts += p * (ll)uni.size();
        for (auto& X : uni) {
            ld m[4] = {1, 0, 0, 1};
            for (int k = 0; k < p; k++) { ld j = -2 * a * X[k], A = j * m[0] + m[2], B = j * m[1] + m[3], c = b * m[0], d = b * m[1]; m[0] = A; m[1] = B; m[2] = c; m[3] = d; }
            ld tr = m[0] + m[3], det = powl(-b, p), dis = tr * tr / 4 - det, l = dis >= 0 ? fabsl(tr) / 2 + sqrtl(dis) : sqrtl(fabsl(det));
            if (p == 16) { strong = max(strong, l); weak = min(weak, l); }
            if (p > 1) for (ld v : X) leftm = min(leftm, v);
        }
        fprintf(stderr, "%d: %zu (%zu words)\n", p, uni.size(), found.size());
    }
    printf("{\"orbits\": ["); for (int i = 0; i < 16; i++) printf("%s%lld", i ? ", " : "", n[i]);
    printf("], \"points\": %lld, \"strongest\": %.12Lg, \"weakest\": %.12Lg, \"leftmost\": %.14Lg}\n", pts, strong, weak, leftm);
}

// ---- sponge: union-find that also knows the way to the root
void sponge() {
    const int I = 200000, J = 24, K = 10; const int n = I * J * K; vector<char> on(n); for (int a = 0; a < n; a++) on[a] = h((u64)a + 1) < 1320000000u;
    vector<int> up(n); iota(up.begin(), up.end(), 0); vector<array<int, 3>> w(n, {0, 0, 0});       // w: steps from the cell to up
    struct R { int a, b, c; };
    auto root = [&](int a) { array<int, 3> s{0, 0, 0}; int r = a; while (up[r] != r) { for (int t = 0; t < 3; t++) s[t] += w[r][t]; r = up[r]; }
        array<int, 3> rest = s; while (up[a] != r && a != r) { int nx = up[a]; auto old = w[a]; up[a] = r; w[a] = rest; for (int t = 0; t < 3; t++) rest[t] -= old[t]; a = nx; } return make_pair(r, s); };
    vector<int> size(n, 1); map<int, vector<array<ll, 3>>> wind; vector<pair<int, array<ll, 3>>> loops;
    ll filled = 0, pairs = 0, sq = 0, cubes = 0;
    for (int i = 0; i < I; i++) for (int j = 0; j < J; j++) for (int k = 0; k < K; k++) {
        int i1 = (i + 1) % I, j1 = (j + 1) % J, k1 = (k + 1) % K; auto id = [&](int x, int y, int z) { return (x * J + y) * K + z; };
        int a = id(i, j, k); if (!on[a]) continue; filled++;
        bool A = on[id(i1, j, k)], B = on[id(i, j1, k)], D = on[id(i, j, k1)], AB = A && B && on[id(i1, j1, k)], AD = A && D && on[id(i1, j, k1)], BD = B && D && on[id(i, j1, k1)];
        pairs += A + B + D; sq += AB + AD + BD; cubes += AB && AD && BD && on[id(i1, j1, k1)];
        int nb[3] = {id(i1, j, k), id(i, j1, k), id(i, j, k1)}; bool has[3] = {A, B, D};
        for (int t = 0; t < 3; t++) if (has[t]) {
            auto [ra, sa] = root(a); auto [rb, sb] = root(nb[t]); array<int, 3> e{0, 0, 0}; e[t] = 1;    // a -> nb is e
            array<int, 3> d; for (int q = 0; q < 3; q++) d[q] = -sa[q] + e[q] + sb[q];                    // way from ra to rb
            if (ra == rb) { if (d[0] || d[1] || d[2]) loops.push_back({ra, {d[0] / I, d[1] / J, d[2] / K}}); }
            else if (size[ra] <= size[rb]) { up[ra] = rb; w[ra] = d; size[rb] += size[ra]; }
            else { up[rb] = ra; w[rb] = {-d[0], -d[1], -d[2]}; size[ra] += size[rb]; }
        }
    }
    for (auto& [r, v] : loops) wind[root(r).first].push_back(v);
    ll clusters = 0, big = 0, r1 = 0, r2 = 0, r3 = 0, skew = 0;
    for (int a = 0; a < n; a++) if (on[a] && up[a] == a) { clusters++; big = max<ll>(big, size[a]); }
    for (auto& [r, V] : wind) {
        int rank = 1; array<ll, 3> f = V[0], c{0, 0, 0};
        for (auto& v : V) { array<ll, 3> x{f[1] * v[2] - f[2] * v[1], f[2] * v[0] - f[0] * v[2], f[0] * v[1] - f[1] * v[0]}; if (rank == 1 && (x[0] || x[1] || x[2])) { rank = 2; c = x; } }
        if (rank == 2) for (auto& v : V) if (c[0] * v[0] + c[1] * v[1] + c[2] * v[2]) rank = 3;
        r1 += rank == 1; r2 += rank == 2; r3 += rank == 3; if (rank == 1) skew += (f[0] != 0) + (f[1] != 0) + (f[2] != 0) >= 2;
    }
    fprintf(stderr, "rank 3: %lld\n", r3);
    printf("{\"filled\": %lld, \"clusters\": %lld, \"largest\": %lld, \"rank_1\": %lld, \"rank_2\": %lld, \"skew\": %lld, \"euler\": %lld}\n", filled, clusters, big, r1, r2, skew, filled - pairs + sq - cubes);
}

// ---- discs: the free arcs of every circle, put together to closed borders
void discs() {
    const int n = 6000; vector<ld> X(n), Y(n), R(n); auto H = [](u64 a) { return (ld)h(a + 1000001) / 4294967296.0L; };
    for (int d = 0; d < n; d++) { X[d] = H(3 * d) * 1000; Y[d] = H(3 * d + 1) * 1000; R[d] = 2 + H(3 * d + 2) * 10; }
    struct Arc { int d; ld a, b; bool used; }; vector<Arc> arcs; const ld T = 2 * acosl(-1.0L); ll hidden = 0; vector<int> up(n); iota(up.begin(), up.end(), 0);
    auto f = [&](int a) { while (up[a] != a) a = up[a] = up[up[a]]; return a; }; ld near = 9;
    for (int d = 0; d < n; d++) {
        vector<pair<ld, ld>> cov; bool in = false;
        for (int e = 0; e < n; e++) if (e != d) {
            ld dx = X[e] - X[d], dy = Y[e] - Y[d], q = hypotl(dx, dy); near = min({near, fabsl(q - R[d] - R[e]), fabsl(q - fabsl(R[d] - R[e]))});
            if (q >= R[d] + R[e]) continue; up[f(d)] = f(e);
            if (q <= R[e] - R[d]) { in = true; break; } if (q <= R[d] - R[e]) continue;
            ld m = atan2l(dy, dx), v = acosl((R[d] * R[d] + q * q - R[e] * R[e]) / (2 * R[d] * q)), a = m - v, b = m + v; while (a < 0) { a += T; b += T; } while (a >= T) { a -= T; b -= T; }
            if (b > T) { cov.push_back({a, T}); cov.push_back({0, b - T}); } else cov.push_back({a, b});
        }
        if (in) { hidden++; continue; }
        sort(cov.begin(), cov.end()); ld at = 0; size_t before = arcs.size();
        for (auto [a, b] : cov) { if (a > at) arcs.push_back({d, at, a, false}); at = max(at, b); } if (at < T) arcs.push_back({d, at, T, false});
        if (arcs.size() == before) hidden++;
    }
    ld area = 0, border = 0; vector<ld> part(arcs.size());
    for (size_t k = 0; k < arcs.size(); k++) { auto& a = arcs[k]; ld r = R[a.d], s = a.b - a.a; border += r * s; part[k] = r / 2 * (X[a.d] * (sinl(a.b) - sinl(a.a)) - Y[a.d] * (cosl(a.b) - cosl(a.a)) + r * s); area += part[k]; }
    // next arc: the one that begins where this one ends
    vector<pair<ld, int>> begin; auto px = [&](int k, bool e) { auto& a = arcs[k]; return X[a.d] + R[a.d] * cosl(e ? a.b : a.a); }; auto py = [&](int k, bool e) { auto& a = arcs[k]; return Y[a.d] + R[a.d] * sinl(e ? a.b : a.a); };
    for (size_t k = 0; k < arcs.size(); k++) begin.push_back({px(k, false), (int)k}); sort(begin.begin(), begin.end());
    ll pos = 0, holes = 0; ld small = 1e9; int bad = 0;
    for (size_t s = 0; s < arcs.size(); s++) if (!arcs[s].used) {
        ld A = 0; int k = s;
        while (!arcs[k].used) {
            arcs[k].used = true; A += part[k]; ld ex = px(k, true), ey = py(k, true), best = 1e-9L; int nx = -1;
            for (auto it = lower_bound(begin.begin(), begin.end(), make_pair(ex - 1e-9L, -1)); it != begin.end() && it->first < ex + 1e-9L; ++it) { ld q = hypotl(px(it->second, false) - ex, py(it->second, false) - ey); if (q < best) { best = q; nx = it->second; } }
            if (nx < 0) { bad++; break; } k = nx;
        }
        if (A > 0) pos++; else { holes++; small = min(small, -A); }
    }
    ll pieces = 0; for (int d = 0; d < n; d++) pieces += f(d) == d;
    fprintf(stderr, "open ends %d, outer borders %lld, nearly touching %.3Lg\n", bad, pos, near);
    printf("{\"area\": %.15Lg, \"border\": %.15Lg, \"pieces\": %lld, \"holes\": %lld, \"hidden\": %lld, \"smallest_hole\": %.10Lg}\n", area, border, pieces, holes, hidden, small);
}

// ---- recurrence: row by row for the vertical lines, diagonal by diagonal for the others
void recurrence() {
    const int L = 120000, N = 119986; vector<int8_t> s(L + 64); ll w = 0;
    for (int i = 0; i < L; i++) { if (i) w += (ll)(h((u64)i + 2000001) % 7) - 3; ll m = ((w + 3 * (i % 50)) % 200 + 200) % 200; s[i] = (int8_t)abs((int)m - 100); }
    int k = thread::hardware_concurrency(); struct S { ll pts = 0, vp = 0, vl = 0, wn = 0, wl = 0, dl = 0; vector<ll> diag = vector<ll>(N + 1, 0); }; vector<S> A(k); vector<thread> T;
    for (int t = 0; t < k; t++) T.emplace_back([&, t] {
        S& a = A[t]; vector<uint8_t> r(N + 32);
        for (int i = t; i < N; i += k) {
            int x = s[i], y = s[i + 7], z = s[i + 14];
            for (int j = 0; j < N; j++) r[j] = (abs(s[j] - x) <= 4) & (abs(s[j + 7] - y) <= 4) & (abs(s[j + 14] - z) <= 4);
            for (int j = max(0, i - 25); j <= min(N - 1, i + 25); j++) r[j] = 0;
            int run = 0, last = -1;
            for (int j = 0; j < N; j++) { if (r[j]) { if (last >= 0 && j - last > 1) { a.wn++; a.wl = max<ll>(a.wl, j - last - 1); } last = j; run++; a.pts++; } else if (run) { if (run >= 3) a.vp += run; a.vl = max<ll>(a.vl, run); run = 0; } }
            if (run) { if (run >= 3) a.vp += run; a.vl = max<ll>(a.vl, run); }
        }
        for (int d = 26 + t; d < N; d += k) {
            int n = N - d, run = 0;
            for (int i = 0; i < n; i++) r[i] = (abs(s[i] - s[i + d]) <= 4) & (abs(s[i + 7] - s[i + d + 7]) <= 4) & (abs(s[i + 14] - s[i + d + 14]) <= 4);
            for (int i = 0; i < n; i++) if (r[i]) run++; else if (run) { a.diag[run] += 2; run = 0; }
            if (run) a.diag[run] += 2;
        }
    });
    for (auto& t : T) t.join();
    S a; for (auto& b : A) { a.pts += b.pts; a.vp += b.vp; a.vl = max(a.vl, b.vl); a.wn += b.wn; a.wl = max(a.wl, b.wl); for (int l = 0; l <= N; l++) a.diag[l] += b.diag[l]; }
    ll dp = 0, dn = 0, ld_ = 0, all = 0; for (int l = 1; l <= N; l++) { all += l * a.diag[l]; if (a.diag[l]) ld_ = l; if (l >= 4) { dp += l * a.diag[l]; dn += a.diag[l]; } }
    ld e = 0; for (int l = 4; l <= N; l++) if (a.diag[l]) { ld p = (ld)a.diag[l] / dn; e -= p * logl(p); }
    fprintf(stderr, "points by rows %lld, by diagonals %lld\n", a.pts, all);
    printf("{\"points\": %lld, \"diagonal_points\": %lld, \"longest_diagonal\": %lld, \"entropy\": %.14Lg, \"vertical_points\": %lld, \"longest_vertical\": %lld, \"white_lines\": %lld, \"longest_white\": %lld}\n", a.pts, dp, ld_, e, a.vp, a.vl, a.wn, a.wl);
}
int main(int c, char** v) { string t = c > 1 ? v[1] : ""; if (t == "centres") centres(); if (t == "orbits") orbits(); if (t == "sponge") sponge(); if (t == "discs") discs(); if (t == "recurrence") recurrence(); }
