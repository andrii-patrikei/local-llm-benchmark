// exact Burning Ship in fixed point: 64 bits before and 192 bits after the point
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <thread>
#include <atomic>
#include <string>
#include <random>
#include <algorithm>
using namespace std; typedef unsigned __int128 u128; typedef uint64_t u64;
struct F { u64 v[4]; bool neg; };
static int cmp(const F& a, const F& b) { for (int i = 3; i >= 0; i--) if (a.v[i] != b.v[i]) return a.v[i] < b.v[i] ? -1 : 1; return 0; }
static F addm(const F& a, const F& b) { F r; u128 c = 0; for (int i = 0; i < 4; i++) { c += (u128)a.v[i] + b.v[i]; r.v[i] = (u64)c; c >>= 64; } r.neg = a.neg; return r; }
static F subm(const F& a, const F& b) { F r; __int128 c = 0; for (int i = 0; i < 4; i++) { c += (__int128)a.v[i] - b.v[i]; r.v[i] = (u64)c; c >>= 64; } r.neg = a.neg; return r; }
static F add(const F& a, const F& b) { if (a.neg == b.neg) return addm(a, b); int k = cmp(a, b); if (k >= 0) return subm(a, b); return subm(b, a); }
static F mul(const F& a, const F& b) { u64 t[8] = {}; for (int i = 0; i < 4; i++) { u128 c = 0; for (int j = 0; j < 4; j++) { c += (u128)a.v[i] * b.v[j] + t[i + j]; t[i + j] = (u64)c; c >>= 64; } t[i + 4] = (u64)c; } F r; for (int i = 0; i < 4; i++) r.v[i] = t[i + 3]; r.neg = a.neg != b.neg; return r; }
static F parse(string s) { F r{{0, 0, 0, 0}, false}; if (s[0] == '-') { r.neg = true; s = s.substr(1); } size_t p = s.find('.'); string f = p == string::npos ? "" : s.substr(p + 1); for (int i = f.size() - 1; i >= 0; i--) { r.v[3] = f[i] - '0'; u128 rem = 0; for (int k = 3; k >= 0; k--) { rem = (rem << 64) | r.v[k]; r.v[k] = (u64)(rem / 10); rem %= 10; } } r.v[3] = stoull(s.substr(0, p)); return r; }
static string show(F a, int digits) { string s = (a.neg ? "-" : "") + to_string(a.v[3]) + "."; for (int i = 0; i < digits; i++) { a.v[3] = 0; u128 c = 0; for (int k = 0; k < 4; k++) { c += (u128)a.v[k] * 10; a.v[k] = (u64)c; c >>= 64; } s += char('0' + a.v[3]); } return s; }
static F scaled(const F& w, long n, long d) { F r = w; bool ng = n < 0; u64 m = ng ? -n : n; u128 c = 0; for (int i = 0; i < 4; i++) { c += (u128)w.v[i] * m; r.v[i] = (u64)c; c >>= 64; } u128 rem = 0; for (int k = 3; k >= 0; k--) { rem = (rem << 64) | r.v[k]; r.v[k] = (u64)(rem / d); rem %= d; } r.neg = ng; return r; }
static int count(const F& x, const F& y, int N) { F a{{0, 0, 0, 0}, false}, b = a; F a2 = a, b2 = a; for (int n = 1; n <= N; n++) { F ab = mul(a, b); ab.neg = false; F d = addm(ab, ab); F m = b2; m.neg = true; a = add(add(a2, m), x); b = add(d, y); a2 = mul(a, a); b2 = mul(b, b); a2.neg = b2.neg = false; F r = addm(a2, b2); if (r.v[3] > 4 || (r.v[3] == 4 && (r.v[0] | r.v[1] | r.v[2]))) return n; } return 0; }
int main(int c, char** v) { // ship cx cy width cols rows N out | ship dive seed
    int T = thread::hardware_concurrency();
    auto draw = [&](F x, F y, F w, int W, int H, int N) { vector<uint16_t> o(W * H); atomic<int> row{0}; vector<thread> P; for (int t = 0; t < T; t++) P.emplace_back([&] { for (int i; (i = row++) < H;) for (int j = 0; j < W; j++) o[i * W + j] = count(add(x, scaled(w, j - W / 2, W)), add(y, scaled(w, i - H / 2, W)), N); }); for (auto& t : P) t.join(); return o; };
    if (string(v[1]) == "dive") {
        mt19937 g(atoi(v[2])); F x = parse("-1.7"), y = parse("-0.03"), w = parse("0.2"); const int W = 48, H = 32; int N = 400;
        for (int z = 0; z < 33; z++) { auto o = draw(x, y, w, W, H, N); vector<pair<int, int>> e; for (int k = 0; k < W * H; k++) if (o[k]) e.push_back({o[k], k}); sort(e.begin(), e.end()); if (e.size() < 50) { printf("lost\n"); return 1; } vector<pair<double, int>> sm; for (int i = 2; i < H - 2; i++) for (int j = 2; j < W - 2; j++) { int k = i * W + j; if (!o[k]) continue; double d = 0; for (int p = -2; p <= 2; p++) for (int q = -2; q <= 2; q++) d += fabs(log(1.0 + o[k + p * W + q]) - log(1.0 + o[k])); if (d / 25 < 0.12 && d / 25 > 0.004) sm.push_back({-(double)o[k], k}); } sort(sm.begin(), sm.end()); int k = sm.empty() ? e[e.size() - 1 - g() % 4].second : sm[g() % max<size_t>(1, sm.size() / 25)].second; int med = e[e.size() / 2].first, mx = e.back().first; if (z % 8 == 0 || z > 30) printf("%d width 2e-%d median %d max %d inside %zu\n", z, z + 1, med, mx, W * H - e.size()); x = add(x, scaled(w, k % W - W / 2, W)); y = add(y, scaled(w, k / W - H / 2, W)); w = scaled(w, 1, 10); N = min(60000, mx * 3 + 400); }
        printf("%s %s\n", show(x, 45).c_str(), show(y, 45).c_str()); return 0; }
    int W = atoi(v[5]), H = atoi(v[6]), N = atoi(v[7]); auto o = draw(parse(v[2]), parse(v[3]), parse(v[4]), W, H, N); FILE* f = fopen(v[8], "wb"); fwrite(o.data(), 2, o.size(), f); fclose(f);
}
