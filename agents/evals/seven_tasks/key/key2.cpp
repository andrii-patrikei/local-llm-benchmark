// The right answers of the five tasks, second way: other methods than key1.cpp. g++ -O2 -march=native -std=c++17 -pthread key2.cpp -o key2 && ./key2 <task>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
typedef long long ll; typedef long double ld; typedef complex<ld> C; typedef uint64_t u64;
static uint32_t h(u64 a) { a *= 11400714819323198485ULL; a = (a ^ (a >> 30)) * 13787848793156543929ULL; a = (a ^ (a >> 27)) * 10723151780598845931ULL; a ^= a >> 31; return a >> 32; }

// ---- centres: plain Newton from many places on circles far outside, until the known number (2^14 minus the smaller periods) is there
void centres() {
    const int P = 15; map<pair<ll, ll>, vector<C>> seen; vector<C> r; const ld cell = 1e-6L;
    auto add = [&](C c) { ll a = floorl(c.real() / cell), b = floorl(c.imag() / cell); for (ll i = a - 1; i <= a + 1; i++) for (ll j = b - 1; j <= b + 1; j++) { auto it = seen.find({i, j}); if (it != seen.end()) for (C o : it->second) if (abs(o - c) < 1e-14L) return; } seen[{a, b}].push_back(c); r.push_back(c); };
    mt19937_64 g(5); uniform_real_distribution<double> U(0, 1); ll starts = 0;
    auto go = [&](C c) {
        starts++; ld old = 9; for (int t = 0; t < 400; t++) { C q = c, d = 1; for (int k = 1; k < P; k++) { d = 2.0L * q * d + 1.0L; q = q * q + c; if (norm(q) > 1e300L) { for (int m = k + 1; m < P; m++) d *= 2; break; } } C s = q / d; c -= s; ld v = abs(s); if (v < 1e-17L || (v < 1e-15L && v >= old)) { C z = c; for (int k = 1; k < P; k++) { if (abs(z) < 1e-11L) return; z = z * z + c; } if (abs(z) > 1e-6L) return; add(c); if (fabsl(c.imag()) > 1e-13L) add(conj(c)); return; } old = v; } };
    for (int ring = 0; ring < 3; ring++) for (int k = 0; k < 40000; k++) { ld a = M_PI * (k + U(g)) / 40000; go(polar<ld>(2.0L + 0.4L * ring, a)); }
    while (r.size() < 16365 && starts < 3000000) { C b = r[g() % r.size()]; ld w = powl(10, -1 - 8 * U(g)); go(b + C(w * (U(g) - .5), w * (U(g) - .5))); }
    ld sum = 0, best = 9; ll re = 0, left = 0; sort(r.begin(), r.end(), [](C a, C b) { return a.imag() < b.imag(); });
    for (size_t i = 0; i < r.size(); i++) { sum += abs(r[i]); re += fabsl(r[i].imag()) < 1e-13L; left += r[i].real() < -1.3L; for (size_t j = i + 1; j < r.size() && r[j].imag() - r[i].imag() < best; j++) best = min(best, abs(r[i] - r[j])); }
    // number of angles k / (2^15 - 1) with exact period 15 is twice the number of centres. A disc of period 15 hangs at a rational turn p/q of a centre of period 15 / q
    ll disc = 0; auto N = [](int p) { return p == 1 ? 1 : p == 3 ? 3 : 15; }; for (int q : {3, 5, 15}) { int turns = 0; for (int t = 1; t < q; t++) turns += __gcd(t, q) == 1; disc += turns * N(15 / q); }
    fprintf(stderr, "%lld starts\n", starts);
    printf("{\"count\": %zu, \"real\": %lld, \"left\": %lld, \"cardioids\": %lld, \"closest\": %.12Lg, \"sum_abs\": %.15Lg}\n", r.size(), re, left, (ll)r.size() - disc, best, sum);
}

// ---- orbits: Newton in the plane for f^p(z) = z from very many starting points
void orbits() {
    const ld a = 1.4L, b = 0.3L; mt19937_64 g(1); uniform_real_distribution<double> U(0, 1); vector<ll> n; ld strong = 0, weak = 1e99L, leftm = 9; ll pts = 0;
    for (int p = 1; p <= 16; p++) {
        set<array<ll, 2>> known; ll orb = 0; ld x = 0.1L, y = 0.1L; for (int t = 0; t < 1000; t++) { ld u = 1 - a * x * x + y; y = b * x; x = u; }
        for (ll s = 0; s < 1500000; s++) {
            ld X, Y; if (s % 3) { ld u = 1 - a * x * x + y; y = b * x; x = u; X = x; Y = y; } else { X = -1.5L + 3 * U(g); Y = b * (-1.5L + 3 * U(g)); }
            bool ok = false; ld m[4], tr = 0;
            for (int it = 0; it < 12; it++) {
                ld u = X, v = Y; m[0] = m[3] = 1; m[1] = m[2] = 0;
                for (int k = 0; k < p; k++) { ld j = -2 * a * u, A = j * m[0] + m[2], B = j * m[1] + m[3], c = b * m[0], d = b * m[1]; m[0] = A; m[1] = B; m[2] = c; m[3] = d; ld q = 1 - a * u * u + v; v = b * u; u = q; if (fabsl(u) > 1e6L) break; }
                if (!(fabsl(u) < 1e6L)) break;
                ld fx = u - X, fy = v - Y, A = m[0] - 1, D = m[3] - 1, det = A * D - m[1] * m[2], dx = (-fx * D + fy * m[1]) / det, dy = (-fy * A + fx * m[2]) / det; X += dx; Y += dy;
                if (it == 1 && fabsl(dx) > 0.1L) break; if (fabsl(dx) + fabsl(dy) < 1e-16L) { ok = true; tr = m[0] + m[3]; break; }
            }
            if (!ok) continue; array<ll, 2> key{llroundl(X * 1e9L), llroundl(Y * 1e9L)}; bool old = false; for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++) old |= known.count({key[0] + i, key[1] + j}); if (old) continue;
            ld u = X, v = Y; int per = 0; vector<array<ld, 2>> O; do { O.push_back({u, v}); ld q = 1 - a * u * u + v; v = b * u; u = q; per++; } while (per < p && fabsl(u - X) + fabsl(v - Y) > 1e-9L);
            for (auto& o : O) known.insert({llroundl(o[0] * 1e9L), llroundl(o[1] * 1e9L)}); if (per != p) continue;
            orb++; ld det = powl(-b, p), dis = tr * tr / 4 - det, l = dis >= 0 ? fabsl(tr) / 2 + sqrtl(dis) : sqrtl(fabsl(det)); if (p == 16) { strong = max(strong, l); weak = min(weak, l); } if (p > 1) for (auto& o : O) leftm = min(leftm, o[0]);
        }
        n.push_back(orb); pts += p * orb;
    }
    printf("{\"orbits\": ["); for (int i = 0; i < 16; i++) printf("%s%lld", i ? ", " : "", n[i]); printf("], \"points\": %lld, \"strongest\": %.12Lg, \"weakest\": %.12Lg, \"leftmost\": %.14Lg}\n", pts, strong, weak, leftm);
}

// ---- sponge: walks through every cluster and gives every cell a place in the unrolled sponge
void sponge() {
    const int S[3] = {200000, 24, 10}; const int n = S[0] * S[1] * S[2]; auto on = [&](int a) { return h((u64)a + 1) < 1320000000u; }; vector<char> f(n); ll filled = 0; for (int a = 0; a < n; a++) filled += f[a] = on(a);
    auto id = [&](int i, int j, int k) { return (((i % S[0] + S[0]) % S[0]) * S[1] + (j % S[1] + S[1]) % S[1]) * S[2] + (k % S[2] + S[2]) % S[2]; };
    vector<array<int, 3>> pos(n); vector<char> seen(n, 0); ll clusters = 0, big = 0, r1 = 0, r2 = 0, skew = 0; vector<int> q;
    for (int s = 0; s < n; s++) if (f[s] && !seen[s]) {
        clusters++; q.assign(1, s); seen[s] = 1; pos[s] = {s / S[2] / S[1], s / S[2] % S[1], s % S[2]}; set<array<int, 3>> W;
        for (size_t t = 0; t < q.size(); t++) { auto p = pos[q[t]]; for (int d = 0; d < 3; d++) for (int e = -1; e <= 1; e += 2) { auto z = p; z[d] += e; int b = id(z[0], z[1], z[2]); if (!f[b]) continue; if (!seen[b]) { seen[b] = 1; pos[b] = z; q.push_back(b); } else if (pos[b] != z) { array<int, 3> v; for (int c = 0; c < 3; c++) v[c] = (z[c] - pos[b][c]) / S[c]; W.insert(v); } } }
        big = max<ll>(big, q.size()); if (W.empty()) continue;
        double M[3][3] = {}; for (auto& v : W) for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) M[a][b] += (double)v[a] * v[b];        // rank = rank of the sum of v v^T
        int rank = 0; bool used[3] = {}; for (int c = 0; c < 3; c++) { int r = -1; for (int k = 0; k < 3; k++) if (!used[k] && fabs(M[k][c]) > 1e-6 && (r < 0 || fabs(M[k][c]) > fabs(M[r][c]))) r = k; if (r < 0) continue; used[r] = true; rank++; for (int k = 0; k < 3; k++) if (k != r) { double w = M[k][c] / M[r][c]; for (int l = 0; l < 3; l++) M[k][l] -= w * M[r][l]; } }
        r1 += rank == 1; r2 += rank == 2; if (rank == 1) { auto v = *W.begin(); skew += (v[0] != 0) + (v[1] != 0) + (v[2] != 0) > 1; }
    }
    ll eight = 0;                                       // every 2x2x2 box gives its share: cells 1/8, pairs 1/4, squares 1/2, cubes 1
    for (int i = 0; i < S[0]; i++) for (int j = 0; j < S[1]; j++) for (int k = 0; k < S[2]; k++) { int b[8], c = 0, p = 0, s = 0; for (int t = 0; t < 8; t++) c += b[t] = f[id(i + (t & 1), j + (t >> 1 & 1), k + (t >> 2))]; for (int t = 0; t < 8; t++) for (int d = 1; d < 8; d *= 2) if (!(t & d)) { p += b[t] && b[t | d]; for (int e = d * 2; e < 8; e *= 2) if (!(t & e)) s += b[t] && b[t | d] && b[t | e] && b[t | d | e]; } eight += c - 2 * p + 4 * s - 8 * (c == 8); }
    printf("{\"filled\": %lld, \"clusters\": %lld, \"largest\": %lld, \"rank_1\": %lld, \"rank_2\": %lld, \"skew\": %lld, \"euler\": %lld}\n", filled, clusters, big, r1, r2, skew, eight / 8);
}

// ---- discs: cuts the plane into thin strips at every x where something changes. In a strip the arcs keep their order
void discs() {
    const int n = 6000; vector<ld> X(n), Y(n), R(n), ev; auto H = [](u64 a) { return (ld)h(a + 1000001) / 4294967296.0L; };
    for (int d = 0; d < n; d++) { X[d] = H(3 * d) * 1000; Y[d] = H(3 * d + 1) * 1000; R[d] = 2 + H(3 * d + 2) * 10; ev.push_back(X[d] - R[d]); ev.push_back(X[d] + R[d]); }
    for (int a = 0; a < n; a++) for (int b = a + 1; b < n; b++) { ld dx = X[b] - X[a], dy = Y[b] - Y[a], q2 = dx * dx + dy * dy, q = sqrtl(q2); if (q >= R[a] + R[b] || q <= fabsl(R[a] - R[b])) continue; ld t = (R[a] * R[a] - R[b] * R[b] + q2) / (2 * q), u = sqrtl(max<ld>(0, R[a] * R[a] - t * t)); ev.push_back(X[a] + (t * dx - u * dy) / q); ev.push_back(X[a] + (t * dx + u * dy) / q); }
    sort(ev.begin(), ev.end()); vector<int> order(n); iota(order.begin(), order.end(), 0); sort(order.begin(), order.end(), [&](int a, int b) { return X[a] - R[a] < X[b] - R[b]; });
    struct Edge { int d; int up; }; struct Gap { Edge lo, hi; int id; }; vector<ld> garea; vector<int> gp; vector<int> pp; auto find = [](vector<int>& p, int a) { while (p[a] != a) a = p[a] = p[p[a]]; return a; };
    auto at = [&](Edge e, ld x) { ld u = R[e.d] * R[e.d] - (x - X[e.d]) * (x - X[e.d]); return Y[e.d] + (e.up ? 1 : -1) * sqrtl(max<ld>(0, u)); };
    auto prim = [&](int d, ld x) { ld t = max<ld>(-1, min<ld>(1, (x - X[d]) / R[d])); return R[d] * R[d] / 2 * (asinl(t) + t * sqrtl(max<ld>(0, 1 - t * t))); };
    auto integral = [&](Edge e, ld a, ld b) { return Y[e.d] * (b - a) + (e.up ? 1 : -1) * (prim(e.d, b) - prim(e.d, a)); };
    auto length = [&](Edge e, ld a, ld b) { auto f = [&](ld x) { return asinl(max<ld>(-1, min<ld>(1, (x - X[e.d]) / R[e.d]))); }; return R[e.d] * (f(b) - f(a)); };
    vector<Gap> oldg, oldp; vector<char> visible(n, 0); ld area = 0, border = 0; vector<int> active; size_t nx = 0; ll outside = -1;
    garea.push_back(1e30L); gp.push_back(0);            // 0 is the open plane
    for (size_t s = 0; s + 1 < ev.size(); s++) {
        ld a = ev[s], b = ev[s + 1]; if (b - a < 1e-15L) continue; ld m = (a + b) / 2;
        while (nx < order.size() && X[order[nx]] - R[order[nx]] < m) active.push_back(order[nx++]);
        active.erase(remove_if(active.begin(), active.end(), [&](int d) { return X[d] + R[d] <= m; }), active.end());
        vector<pair<ld, Edge>> E; for (int d : active) { E.push_back({at({d, 0}, m), {d, 0}}); E.push_back({at({d, 1}, m), {d, 1}}); } sort(E.begin(), E.end(), [](auto& p, auto& q) { return p.first < q.first; });
        vector<Gap> g, p; int depth = 0; Edge lo{0, 0}, last{0, 0}; bool any = false;
        for (auto& [v, e] : E) { if (!e.up) { if (depth++ == 0) { if (any) { g.push_back({last, e, (int)gp.size()}); gp.push_back(gp.size()); garea.push_back(integral(e, a, b) - integral(last, a, b)); } lo = e; } } else if (--depth == 0) { p.push_back({lo, e, (int)pp.size()}); pp.push_back(pp.size()); area += integral(e, a, b) - integral(lo, a, b); border += length(e, a, b) + length(lo, a, b); visible[e.d] = visible[lo.d] = 1; last = e; any = true; } }
        // neighbours over the cut at x = a. The outer parts of the plane belong to the open plane
        const ld eps = 1e-10L; auto touch = [&](vector<Gap>& O, vector<Gap>& N, vector<int>& P) { size_t i = 0, j = 0; while (i < O.size() && j < N.size()) { ld l = max(at(O[i].lo, a), at(N[j].lo, a)), u = min(at(O[i].hi, a), at(N[j].hi, a)); if (u - l > eps) P[find(P, O[i].id)] = find(P, N[j].id); if (at(O[i].hi, a) < at(N[j].hi, a)) i++; else j++; } };
        touch(oldg, g, gp); touch(oldp, p, pp);
        auto open = [&](vector<Gap>& G, vector<Gap>& other) { for (auto& q : G) { ld l = at(q.lo, a), u = at(q.hi, a); if (other.empty() ? u - l > eps : (l < at(other.front().lo, a) - eps && u - l > eps) || (u > at(other.back().hi, a) + eps && u - l > eps)) gp[find(gp, q.id)] = find(gp, 0); } };
        open(g, oldp); open(oldg, p); oldg = g; oldp = p;
    }
    (void)outside; map<int, ld> H2; for (size_t k = 1; k < gp.size(); k++) if (find(gp, k) != find(gp, 0)) H2[find(gp, k)] += garea[k]; ld small = 1e9; for (auto& [k, v] : H2) small = min(small, v); set<int> P; for (size_t k = 0; k < pp.size(); k++) P.insert(find(pp, k));
    printf("{\"area\": %.15Lg, \"border\": %.15Lg, \"pieces\": %zu, \"holes\": %zu, \"hidden\": %lld, \"smallest_hole\": %.10Lg}\n", area, border, P.size(), H2.size(), (ll)count(visible.begin(), visible.end(), 0), small);
}

// ---- recurrence: only the recurrences are stored, found over a table of the places
void recurrence() {
    const int L = 120000, N = 119986; vector<int> s(L); ll w = 0; for (int i = 0; i < L; i++) { if (i) w += (ll)(h((u64)i + 2000001) % 7) - 3; ll m = (w + 3 * (i % 50)) % 200; if (m < 0) m += 200; s[i] = (int)llabs(m - 100); }
    unordered_map<int, vector<int>> T; auto box = [](int a, int b, int c) { return (a * 64 + b) * 64 + c; }; for (int j = 0; j < N; j++) T[box(s[j] / 5, s[j + 7] / 5, s[j + 14] / 5)].push_back(j);
    ll pts = 0, vp = 0, vl = 0, wn = 0, wl = 0; map<ll, ll> diag; vector<pair<int, int>> open, now;       // open: (j, length) of the diagonal lines that end in the row before
    vector<int> J;
    for (int i = 0; i <= N; i++) {
        J.clear();
        if (i < N) { int A = s[i] / 5, B = s[i + 7] / 5, D = s[i + 14] / 5; for (int a = max(0, A - 1); a <= A + 1; a++) for (int b = max(0, B - 1); b <= B + 1; b++) for (int d = max(0, D - 1); d <= D + 1; d++) { auto it = T.find(box(a, b, d)); if (it == T.end()) continue; for (int j : it->second) if (abs(i - j) > 25 && abs(s[i] - s[j]) < 5 && abs(s[i + 7] - s[j + 7]) < 5 && abs(s[i + 14] - s[j + 14]) < 5) J.push_back(j); } sort(J.begin(), J.end()); }
        pts += J.size();
        for (size_t a = 0; a < J.size();) { size_t b = a + 1; while (b < J.size() && J[b] == J[b - 1] + 1) b++; ll len = b - a; if (len >= 3) vp += len; vl = max(vl, len); if (b < J.size()) { wn++; wl = max<ll>(wl, J[b] - J[b - 1] - 1); } a = b; }
        now.clear(); size_t k = 0; for (int j : J) { while (k < open.size() && open[k].first < j - 1) diag[open[k++].second]++; if (k < open.size() && open[k].first == j - 1) now.push_back({j, open[k++].second + 1}); else now.push_back({j, 1}); } while (k < open.size()) diag[open[k++].second]++; swap(open, now);
    }
    ll dp = 0, dn = 0; for (auto& [l, c] : diag) if (l >= 4) { dp += l * c; dn += c; } ld e = 0; for (auto& [l, c] : diag) if (l >= 4) e += (ld)c / dn * logl((ld)dn / c);
    printf("{\"points\": %lld, \"diagonal_points\": %lld, \"longest_diagonal\": %lld, \"entropy\": %.14Lg, \"vertical_points\": %lld, \"longest_vertical\": %lld, \"white_lines\": %lld, \"longest_white\": %lld}\n", pts, dp, diag.rbegin()->first, e, vp, vl, wn, wl);
}
int main(int c, char** v) { string t = c > 1 ? v[1] : ""; if (t == "centres") centres(); if (t == "orbits") orbits(); if (t == "sponge") sponge(); if (t == "discs") discs(); if (t == "recurrence") recurrence(); }
