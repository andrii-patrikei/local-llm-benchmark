// The right answers of the real test a second time: another language, plain loops, own way to read the files. Prints name=value lines.
//   g++ -O2 -std=c++20 key.cpp -o key && ./key movement.csv iris.csv digits.csv
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <vector>
using namespace std;
typedef vector<double> V;
typedef vector<V> M;
typedef vector<int> I;

vector<vector<string>> table(const char* path) {
    ifstream f(path, ios::binary);
    string s((istreambuf_iterator<char>(f)), {}), cell;
    vector<vector<string>> out(1);
    bool in = false;
    for (size_t i = 0; i < s.size(); i++) {
        char c = s[i];
        if (in) { if (c == '"') { if (i + 1 < s.size() && s[i + 1] == '"') cell += '"', i++; else in = false; } else cell += c; }
        else if (c == '"') in = true;
        else if (c == ',' || c == '\n') { out.back().push_back(cell); cell.clear(); if (c == '\n') out.push_back({}); }
        else if (c != '\r') cell += c;
    }
    if (!cell.empty()) out.back().push_back(cell);
    if (out.back().empty()) out.pop_back();
    return out;
}
double d2(const V& a, const V& b) { double s = 0; for (size_t j = 0; j < a.size(); j++) s += (a[j] - b[j]) * (a[j] - b[j]); return s; }
int nearest(const V& x, const M& W) { int b = 0; double e = 1e300; for (size_t i = 0; i < W.size(); i++) { double d = d2(x, W[i]); if (d < e) e = d, b = i; } return b; }
void fit(const M& X, const I& rows, V& m, V& sd) {
    int p = X[0].size(); m.assign(p, 0); sd.assign(p, 0);
    for (int j = 0; j < p; j++) {
        double lo = 1e300, hi = -1e300;
        for (int r : rows) m[j] += X[r][j], lo = min(lo, X[r][j]), hi = max(hi, X[r][j]);
        m[j] /= rows.size();
        for (int r : rows) sd[j] += (X[r][j] - m[j]) * (X[r][j] - m[j]);
        sd[j] = lo == hi ? 0 : sqrt(sd[j] / (rows.size() - 1));
    }
}
V scale(const V& x, const V& m, const V& sd) { V z(x.size()); for (size_t j = 0; j < x.size(); j++) z[j] = sd[j] == 0 ? 0 : (x[j] - m[j]) / sd[j]; return z; }
M means(const M& Z, const I& y, const I& rows) { M m(7, V(Z[0].size())); V n(7); for (int r : rows) { n[y[r] - 1]++; for (size_t j = 0; j < Z[r].size(); j++) m[y[r] - 1][j] += Z[r][j]; } for (int t = 0; t < 7; t++) for (double& v : m[t]) v /= n[t]; return m; }
M X, Z; I y, c;                                               // movement
I rows_of(auto ok) { I r; for (int i = 0; i < (int)y.size(); i++) if (ok(i)) r.push_back(i); return r; }

void batch(M& W, const M& D, int n, int rounds, double a, double b) {
    int N = n * n, p = D[0].size();
    for (int t = 0; t < rounds; t++) {
        double s = a + (b - a) * t / (rounds - 1);
        M sum(N, V(p)); V num(N);                             // first the sums of each winner, then spread them over the grid
        for (auto& x : D) { int w = nearest(x, W); num[w]++; for (int j = 0; j < p; j++) sum[w][j] += x[j]; }
        M New(N, V(p));
        for (int i = 0; i < N; i++) {
            double all = 0;
            for (int w = 0; w < N; w++) if (num[w] > 0) {
                double r = i / n - w / n, k = i % n - w % n, h = exp(-(r * r + k * k) / (2 * s * s));
                all += h * num[w];
                for (int j = 0; j < p; j++) New[i][j] += h * sum[w][j];
            }
            for (double& v : New[i]) v /= all;
        }
        W = New;
    }
}
M start(const M& D, int N) { M W; for (int i = 0; i < N; i++) W.push_back(D[i * D.size() / N]); return W; }
double qe(const M& D, const M& W, int& empty) { double s = 0; set<int> u; for (auto& x : D) { int w = nearest(x, W); u.insert(w); s += sqrt(d2(x, W[w])); } empty = W.size() - u.size(); return s / D.size(); }

void own_scale_and_short() {
    V a(54), b(54); map<pair<int, int>, int> mix; vector<long> right(9), asked(9);
    for (int f = 0; f < 9; f++) {
        I tr = rows_of([&](int i) { return c[i] % 9 != f; }); V m, s; fit(X, tr, m, s);
        M C; for (auto& x : X) C.push_back(scale(x, m, s));
        M mc = means(C, y, tr), mo = means(Z, y, tr);
        for (int i = 0; i < 432; i++) if (c[i] % 9 == f) {
            int p = nearest(C[i], mc) + 1; a[c[i]] += p == y[i]; b[c[i]] += nearest(Z[i], mo) + 1 == y[i];
            if (p != y[i]) mix[{min(p, y[i]), max(p, y[i])}]++;
        }
        for (int k = f; k < 54; k += 9) {
            I r = rows_of([&](int i) { return c[i] == k; });
            for (int bits = 0; bits < 256; bits++) {
                I u; for (int j = 0; j < 8; j++) if (bits >> j & 1) u.push_back(r[j]);
                if (u.size() < 2) continue;
                V m1, s1; fit(X, u, m1, s1);
                for (int i : u) asked[u.size()]++, right[u.size()] += nearest(scale(X[i], m1, s1), mo) + 1 == y[i];
            }
        }
    }
    int better = 0, worse = 0; pair<int, int> top; int most = 0; double sa = 0, sb = 0;
    for (int k = 0; k < 54; k++) better += b[k] > a[k], worse += b[k] < a[k], sa += a[k], sb += b[k];
    for (auto& [p, n] : mix) if (n > most) most = n, top = p;
    printf("own_scale.right_common=%g\nown_scale.right_own=%g\nown_scale.children_better=%d\nown_scale.children_worse=%d\nown_scale.mixed_up=%d,%d,%d\n", sa, sb, better, worse, top.first, top.second, most);
    printf("short_test.share_own="); for (int k = 2; k < 9; k++) printf("%.17g%s", double(right[k]) / asked[k], k < 8 ? "," : "\n");
    int e = 8; while (e > 2 && double(right[e - 1]) / asked[e - 1] > sa / 432) e--;
    printf("short_test.share_common=%.17g\nshort_test.enough=%d\nshort_test.right_with_3=%ld\n", sa / 432, e, right[3]);
}
void children_map() {
    M W = start(Z, 25); batch(W, Z, 5, 50, 2.5, 0.5); int empty; double q = qe(Z, W, empty); int far = 0;
    for (auto& x : Z) { I o(25); iota(o.begin(), o.end(), 0); V d; for (auto& w : W) d.push_back(d2(x, w)); stable_sort(o.begin(), o.end(), [&](int i, int j) { return d[i] < d[j]; }); far += max(abs(o[0] / 5 - o[1] / 5), abs(o[0] % 5 - o[1] % 5)) > 1; }
    int node = 0, group = 0;
    for (int f = 0; f < 9; f++) {
        M T; I ty; for (int i = 0; i < 432; i++) if (c[i] % 9 != f) T.push_back(Z[i]), ty.push_back(y[i]);
        W = start(T, 25); batch(W, T, 5, 50, 2.5, 0.5);
        I g(25); iota(g.begin(), g.end(), 0);                  // the group is the smallest node in it
        for (int left = 25; left > 7; left--) {
            double best = 1e300; int A = 0, B = 0;
            for (int p = 0; p < 25; p++) for (int q = p + 1; q < 25; q++) if (g[p] == p && g[q] == q) {
                double s = 0; int n = 0; for (int i = 0; i < 25; i++) for (int j = 0; j < 25; j++) if (g[i] == p && g[j] == q) s += sqrt(d2(W[i], W[j])), n++;
                if (s / n < best) best = s / n, A = p, B = q;
            }
            for (int& v : g) if (v == B) v = A;
        }
        vector<I> vn(25, I(8)), vg(25, I(8));
        for (size_t i = 0; i < T.size(); i++) { int w = nearest(T[i], W); vn[w][ty[i]]++; vg[g[w]][ty[i]]++; }
        auto name = [](const I& v) { int b = -1, n = 0; for (int t = 1; t < 8; t++) if (v[t] > n) n = v[t], b = t; return b; };
        for (int i = 0; i < 432; i++) if (c[i] % 9 == f) { int w = nearest(Z[i], W); node += name(vn[w]) == y[i]; group += name(vg[g[w]]) == y[i]; }
    }
    printf("children_map.quantization_error=%.17g\nchildren_map.topographic_error=%.17g\nchildren_map.empty_nodes=%d\nchildren_map.right_by_node=%d\nchildren_map.right_by_group=%d\n", q, far / 432.0, empty, node, group);
}
int count(const I& kids, int parts, const I& use) {           // kids: sorted, right answers of all parts
    map<int, int> no; for (size_t i = 0; i < kids.size(); i++) no[kids[i]] = i % parts;
    M U(432); for (int i = 0; i < 432; i++) for (int j : use) U[i].push_back(Z[i][j]);
    int n = 0;
    for (int p = 0; p < parts; p++) {
        M m = means(U, y, rows_of([&](int i) { return no.count(c[i]) && no[c[i]] != p; }));
        for (int i : rows_of([&](int i) { return no.count(c[i]) && no[c[i]] == p; })) n += nearest(U[i], m) + 1 == y[i];
    }
    return n;
}
I choose(const I& kids) {
    I use;
    for (int k = 0; k < 5; k++) { int best = -1, b = 0; for (int j = 0; j < 27; j++) if (!count_if(use.begin(), use.end(), [&](int u) { return u == j; })) { I u = use; u.push_back(j); int n = count(kids, 8, u); if (n > best) best = n, b = j; } use.push_back(b); }
    return use;
}
void honest_features() {
    I all(54); iota(all.begin(), all.end(), 0); I every = choose(all), first, times(27); int honest = 0;
    for (int f = 0; f < 9; f++) {
        I kids; for (int k : all) if (k % 9 != f) kids.push_back(k);
        I use = choose(kids); if (!f) first = use; for (int j : use) times[j]++;
        M U(432); for (int i = 0; i < 432; i++) for (int j : use) U[i].push_back(Z[i][j]);
        M m = means(U, y, rows_of([&](int i) { return c[i] % 9 != f; }));
        for (int i = 0; i < 432; i++) if (c[i] % 9 == f) honest += nearest(U[i], m) + 1 == y[i];
    }
    printf("honest_features.right_honest=%d\nhonest_features.right_convenient=%d\n", honest, count(all, 9, every));
    printf("honest_features.features_all=%d,%d,%d,%d,%d\n", every[0], every[1], every[2], every[3], every[4]);
    printf("honest_features.features_fold_0=%d,%d,%d,%d,%d\nhonest_features.always_chosen=%d\n", first[0], first[1], first[2], first[3], first[4], (int)count_if(times.begin(), times.end(), [](int n) { return n == 9; }));
}
void iris(const char* path) {
    auto t = table(path); M A; I k; map<string, int> kinds;
    for (size_t i = 1; i < t.size(); i++) { V x; for (int j = 0; j < 4; j++) x.push_back(stod(t[i][j])); A.push_back(x); string s = t[i][4]; if (!kinds.count(s)) { int n = kinds.size(); kinds[s] = n; } k.push_back(kinds[s]); }
    I all(150); iota(all.begin(), all.end(), 0); V m, s; fit(A, all, m, s); for (auto& x : A) x = scale(x, m, s);
    V lo(4, 1e9), hi(4, -1e9); for (auto& x : A) for (int j = 0; j < 4; j++) lo[j] = min(lo[j], x[j]), hi[j] = max(hi[j], x[j]);
    int own[2][20] = {}, other[2] = {}, more = 0; double q[2] = {};
    for (int list = 0; list < 2; list++) for (int seed = 1; seed <= 20; seed++) {
        uint64_t x = seed; auto u = [&] { x = (1103515245ull * x + 12345) & 0x7fffffff; return x / 2147483648.0; };
        M W(40, V(4)); for (auto& w : W) for (int j = 0; j < 4; j++) w[j] = lo[j] + u() * (hi[j] - lo[j]);
        for (int t = 0; t < 10000; t++) {
            int i = int(u() * (list ? 300 : 150)); if (i >= 150) i = (i - 150) % 50;      // setosa are the first 50
            int b = nearest(A[i], W); double a = 0.5 - 0.49 * t / 9999, s = 3 - 2.5 * t / 9999;
            for (int n = 0; n < 40; n++) { double r = n / 5 - b / 5, c = n % 5 - b % 5, h = exp(-(r * r + c * c) / (2 * s * s)); for (int j = 0; j < 4; j++) W[n][j] += a * h * (A[i][j] - W[n][j]); }
        }
        vector<I> v(40, I(3)); double e = 0; for (int i = 0; i < 150; i++) { int b = nearest(A[i], W); v[b][k[i]]++; e += sqrt(d2(A[i], W[b])); }
        q[list] += e / 150 / 20;
        for (auto& n : v) { if (n[0] > max(n[1], n[2])) own[list][seed - 1]++; else if (n[1] > max(n[0], n[2]) || n[2] > max(n[0], n[1])) other[list]++; }
    }
    for (int i = 0; i < 20; i++) more += own[1][i] > own[0][i];
    printf("iris_more_often.setosa_nodes_a=%d\niris_more_often.setosa_nodes_b=%d\niris_more_often.others_nodes_a=%d\niris_more_often.others_nodes_b=%d\n", accumulate(own[0], own[0] + 20, 0), accumulate(own[1], own[1] + 20, 0), other[0], other[1]);
    printf("iris_more_often.quantization_error_a=%.17g\niris_more_often.quantization_error_b=%.17g\niris_more_often.maps_with_more=%d\n", q[0], q[1], more);
}
void digits(const char* path) {
    auto t = table(path); M D; for (size_t i = 1; i < t.size(); i++) { V x; for (int j = 0; j < 64; j++) x.push_back(stod(t[i][j])); D.push_back(x); }
    M a = start(D, 256), b = a, g = start(D, 16); batch(a, D, 16, 40, 8, 0.5); batch(b, D, 16, 13, 8, 0.5); batch(g, D, 4, 10, 2, 0.5);
    long work = 10l * 600 * 16;
    for (int n = 8; n <= 16; n *= 2) { M W; for (int i = 0; i < n * n; i++) W.push_back(g[i / n / 2 * (n / 2) + i % n / 2]); g = W; batch(g, D, n, 10, 2, 0.5); work += 10l * 600 * n * n; }
    const char* names[] = {"normal", "growing", "rival"}; M* W[] = {&a, &g, &b}; long w[] = {40l * 600 * 256, work, 13l * 600 * 256};
    for (int i = 0; i < 3; i++) { int e; double q = qe(D, *W[i], e); printf("growing_map.work_%s=%ld\ngrowing_map.error_%s=%.17g\ngrowing_map.empty_%s=%d\n", names[i], w[i], names[i], q, names[i], e); }
}
int main(int n, char** v) {
    if (n < 4) return 1;
    auto t = table(v[1]); set<string> kids; for (size_t i = 1; i < t.size(); i++) kids.insert(t[i][0]);
    for (size_t i = 1; i < t.size(); i++) { c.push_back(distance(kids.begin(), kids.find(t[i][0]))); y.push_back(stoi(t[i][1])); V x; for (int j = 2; j < 29; j++) x.push_back(stod(t[i][j])); X.push_back(x); }
    for (int i = 0; i < (int)X.size(); i++) { V m, s; fit(X, rows_of([&](int r) { return c[r] == c[i]; }), m, s); Z.push_back(scale(X[i], m, s)); }
    own_scale_and_short(); children_map(); honest_features(); iris(v[2]); digits(v[3]);
}
