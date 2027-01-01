// The right answers of the 12 tasks, second way (C++), written from the text again and where possible with another method than key.py.
// g++ -O2 -std=c++17 key.cpp -o key && ./key
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <vector>
using namespace std;
typedef long long ll;
struct Rnd { uint64_t x; int operator()() { x = (x * 1103515245ULL + 12345ULL) % 2147483648ULL; return int(x / 65536); } };
bool first_task = true;
void out(const char* name, vector<pair<const char*, ll>> v) {
    printf("%s \"%s\": {", first_task ? "{" : ",\n", name); first_task = false;
    for (size_t i = 0; i < v.size(); i++) printf("%s\"%s\": %lld", i ? ", " : "", v[i].first, v[i].second);
    printf("}");
}
struct Sets { vector<int> p; Sets(int n) : p(n) { iota(p.begin(), p.end(), 0); } int f(int a) { while (p[a] != a) a = p[a] = p[p[a]]; return a; } void join(int a, int b) { p[f(a)] = f(b); } };

void lakes() {                                              // union of neighbours in place of a search
    const int H = 240, W = 360; Rnd r{11}; vector<int> land(H * W); for (int& c : land) c = r() % 100 < 58;
    Sets s(H * W);
    for (int i = 0; i < H; i++) for (int j = 0; j < W; j++) {
        int a = i * W + j, right = i * W + (j + 1) % W;
        if (land[a] == land[right]) s.join(a, right);
        if (i + 1 < H) {
            int down = a + W; if (land[a] == land[down]) s.join(a, down);
            if (!land[a]) { int dr = (i + 1) * W + (j + 1) % W, dl = (i + 1) * W + (j + W - 1) % W; if (!land[dr]) s.join(a, dr); if (!land[dl]) s.join(a, dl); }
        }
    }
    map<int, int> size; set<int> edge;
    for (int a = 0; a < H * W; a++) { size[s.f(a)]++; if (a < W || a >= (H - 1) * W) edge.insert(s.f(a)); }
    ll isl = 0, big = 0, lk = 0, lc = 0;
    for (auto [root, n] : size) if (land[root]) { isl++; big = max<ll>(big, n); } else if (!edge.count(root)) { lk++; lc += n; }
    out("lakes", {{"islands", isl}, {"largest", big}, {"lakes", lk}, {"lake_cells", lc}});
}
void cells() {                                              // a full grid with a dead frame
    Rnd r{12}; const int n = 60; vector<vector<int>> a(n + 2, vector<int>(n + 2, 0));
    for (int i = 1; i <= n; i++) for (int j = 1; j <= n; j++) a[i][j] = r() % 10 < 4;
    auto count = [&] { ll c = 0; for (auto& x : a) for (int v : x) c += v > 0; return c; };
    ll births = 0, most = count();
    for (int t = 0; t < 100; t++) {
        auto b = a;
        for (int i = 1; i <= n; i++) for (int j = 1; j <= n; j++) {
            int k = -(a[i][j] > 0);
            for (int p = i - 1; p <= i + 1; p++) for (int q = j - 1; q <= j + 1; q++) k += a[p][q] > 0;
            if (a[i][j] == 0) { if (k == 3 || k == 6) { b[i][j] = 1; births++; } }
            else b[i][j] = (a[i][j] == 5 || k < 2 || k > 3) ? 0 : a[i][j] + 1;
        }
        a = b; most = max(most, count());
    }
    ll sum = 0; for (auto& x : a) for (int v : x) sum += v;
    out("cells", {{"alive", count()}, {"age_sum", sum}, {"births", births}, {"most", most}});
}
void bank() {                                               // minute by minute
    Rnd r{13}; const int N = 2000; vector<int> at(N), need(N); int t = 0;
    for (int k = 0; k < N; k++) { t += r() % 5; at[k] = t; need[k] = 3 + r() % 12; }
    int free[3] = {0, 0, 0}, done[3] = {0, 0, 0}; ll busy = 0, served = 0, wait = 0, end = 0; int next = 0;
    for (int now = 0; next < N; now++) {
        for (;;) {
            while (next < N && at[next] + 12 < now) next++;             // gone home
            if (next >= N || at[next] > now) break;
            int c = 0; while (c < 3 && free[c] > now) c++;
            if (c == 3) break;
            served++; wait += now - at[next]; free[c] = now + need[next]; end = max<ll>(end, free[c]); if (c == 1) busy += need[next];
            if (++done[c] % 4 == 0) free[c] += 2;
            next++;
        }
    }
    out("bank", {{"served", served}, {"wait_sum", wait}, {"busy_2", busy}, {"end", end}});
}
void calendar() {                                           // counts every single day
    int len[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31}; ll day = 0, f13 = 0, five = 0, w53 = 0, gap = 0, last = -1; int before = 31;
    for (int y = 1900; y < 2400; y++) {
        bool leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
        int first = day % 7;                                // 0 = Monday
        if (first == 3 || (leap && first == 2)) w53++;
        for (int m = 0; m < 12; m++) {
            int n = len[m] + (m == 1 && leap), sundays = 0;
            for (int d = 1; d <= n; d++, day++) {
                sundays += day % 7 == 6;
                if (d == 13 && day % 7 == 4) { f13 += before == 31; if (last >= 0) gap = max(gap, day - last); last = day; }
            }
            five += sundays == 5; before = n;
        }
    }
    out("calendar", {{"friday_13", f13}, {"five_sundays", five}, {"week_53", w53}, {"longest_gap", gap}});
}
void meetings() {                                           // sorted intervals and a sum of changes
    Rnd r{15}; vector<pair<int, int>> m; vector<int> change(5100, 0);
    for (int k = 0; k < 400; k++) { int a = r() % 5000, n = 1 + r() % 40; m.push_back({a, a + n}); change[a]++; change[a + n]--; }
    sort(m.begin(), m.end());
    ll blocks = 1, longest = 0; int till = m[0].second;
    for (auto [a, b] : m) { if (a > till) { longest = max<ll>(longest, a - till); if (a - till >= 3) blocks++; } till = max(till, b); }
    ll one = 0, two = 0, most = 0, last = 0; int now = 0;
    for (int t = 0; t < 5100; t++) { now += change[t]; one += now > 0; two += now == 2; if (now >= most) { most = now; last = t; } }
    out("meetings", {{"covered", one}, {"exactly_two", two}, {"blocks", blocks}, {"longest_free", longest}, {"most", most}, {"last_most", last}});
}
void league() {                                             // place = 1 + number of better teams
    Rnd r{16}; vector<int> P(21), S(21), G(21);
    for (int a = 1; a <= 19; a++) for (int b = a + 1; b <= 20; b++) {
        int x = r() % 5, y = r() % 5; S[a] += x; S[b] += y; G[a] += y; G[b] += x;
        auto points = [](int me, int other) { if (me == other) return me >= 3 ? 2 : 1; if (me > other) return me >= other + 3 ? 4 : 3; return other - me == 1 ? 1 : 0; };
        P[a] += points(x, y); P[b] += points(y, x);
    }
    ll win = 0, last = 0, sum = 0, same = 0, check = 0;
    for (int a = 1; a <= 20; a++) {
        int place = 1; bool twin = false;
        for (int b = 1; b <= 20; b++) if (a != b) {
            twin |= P[a] == P[b];
            int da = S[a] - G[a], db = S[b] - G[b];
            if (P[b] != P[a] ? P[b] > P[a] : db != da ? db > da : G[b] != G[a] ? G[b] < G[a] : b > a) place++;
        }
        if (place == 1) win = a; if (place == 20) last = a;
        sum += P[a]; same += twin; check += place * a;
    }
    out("league", {{"winner", win}, {"winner_points", P[win]}, {"last", last}, {"points", sum}, {"same_points", same}, {"check", check}});
}
void letters() {                                            // table of all palindromes by length
    Rnd r{17}; string w; for (int i = 0; i < 3000; i++) w += char('a' + r() % 3);
    vector<char> pal(3000, 1); set<string> diff; ll places = 0, longest = 0;       // pal[i]: the piece of the last length that begins at i
    for (int n = 3; n <= 3000; n += 2) {
        vector<char> now(3000, 0); bool any = false;
        for (int i = 0; i + n <= 3000; i++) if (pal[i + 1] && w[i] == w[i + n - 1]) { now[i] = 1; any = true; places++; longest = n; diff.insert(w.substr(i, n)); }
        pal = now; if (!any) break;
    }
    ll runs = 0, aba = 0;
    for (int i = 0; i + 3 <= 3000; i++) runs += w[i] == w[i + 1] && w[i] == w[i + 2] && (i == 0 || w[i - 1] != w[i]) && (i + 3 == 3000 || w[i + 3] != w[i]);
    for (int i = 0; i + 3 <= 3000;) if (w.compare(i, 3, "aba") == 0) { aba++; i += 3; } else i++;
    out("letters", {{"places", places}, {"different", (ll)diff.size()}, {"runs_3", runs}, {"aba", aba}, {"longest", longest}});
}
void recurrence() {                                         // along the diagonals, one half counted twice
    Rnd r{18}; vector<int> s(400); for (int& v : s) v = r() % 50;
    const int n = 397; ll points = 0, lines = 0, lp = 0, longest = 0; vector<int> col(n, 0);
    for (int d = 3; d < n; d++) {
        int run = 0;
        for (int i = 0; i <= n - d; i++) {
            int j = i + d; bool rec = j < n && abs(s[i] - s[j]) <= 6 && abs(s[i + 3] - s[j + 3]) <= 6;
            if (rec) { run++; points += 2; col[i]++; col[j]++; }
            else { if (run >= 2) { lines += 2; lp += 2 * run; } longest = max<ll>(longest, run); run = 0; }
        }
    }
    out("recurrence", {{"points", points}, {"lines", lines}, {"line_points", lp}, {"longest", longest}, {"column", *max_element(col.begin(), col.end())}});
}
void robot() {
    const int n = 50; vector<int> colour(n * n, 0), stood(n * n, 0); int row = 0, col = 0, dr = -1, dc = 0; stood[0] = 1;
    for (int k = 0; k < 20000; k++) {
        int& c = colour[row * n + col]; int a = dr, b = dc;
        if (c == 0) { dr = b; dc = -a; } else if (c == 1) { dr = -b; dc = a; }
        c = c == 2 ? 0 : c + 1;
        row = (row + dr + n) % n; col = (col + dc + n) % n; stood[row * n + col]++;
    }
    out("robot", {{"row", row}, {"column", col}, {"colour_1", count(colour.begin(), colour.end(), 1)}, {"visited", n * n - count(stood.begin(), stood.end(), 0)}, {"most", *max_element(stood.begin(), stood.end())}});
}
void stock() {                                              // whole purchases with a rest
    Rnd r{20}; vector<pair<ll, ll>> lots; ll profit = 0, damage = 0, missing = 0; size_t head = 0;
    for (int k = 0; k < 1500; k++) {
        int kind = r() % 10; ll n = 1 + r() % 20, price = 100 + r() % 400;
        if (kind <= 4) lots.push_back({n, price});
        else if (kind <= 8) {
            ll got = 0;
            while (n && head < lots.size()) { ll t = min(n, lots[head].first); profit -= t * lots[head].second; got += t; n -= t; if (!(lots[head].first -= t)) head++; }
            missing += n; ll pay = got * price; if (got >= 10) pay = pay * 19 / 20; profit += pay;
        } else while (n && lots.size() > head) { ll t = min(n, lots.back().first); damage += t * lots.back().second; n -= t; if (!(lots.back().first -= t)) lots.pop_back(); }
        if (head > lots.size()) head = lots.size();
    }
    ll left = 0, value = 0; for (size_t i = head; i < lots.size(); i++) { left += lots[i].first; value += lots[i].first * lots[i].second; }
    out("stock", {{"profit", profit}, {"damage", damage}, {"left", left}, {"value", value}, {"missing", missing}});
}
void chains() {                                             // with a memory of smaller numbers
    const int N = 100000; vector<int> f(N + 1, 0); vector<ll> hi(N + 1, 1); ll best = 0, bc = -1, twins = 0, total = 0, top = 1, tn = 1;
    for (ll n = 2; n <= N; n++) {
        ll m = n, h = n; int k = 0;
        while (m >= n) { if (m % 2) { k++; m = 3 * m + 1; } else m /= 2; h = max(h, m); }
        f[n] = k + f[m]; hi[n] = max(h, hi[m]);
    }
    for (int n = 1; n <= N; n++) { total += f[n]; if (f[n] >= bc) { bc = f[n]; best = n; } if (n < N) twins += f[n] == f[n + 1]; if (hi[n] > top) { top = hi[n]; tn = n; } }
    out("chains", {{"best_count", bc}, {"best", best}, {"twins", twins}, {"total", total}, {"top", top}, {"top_n", tn}});
}
void filter() {
    Rnd r{22}; const int n = 5000; vector<int> v(n), c(n), y(n); for (int i = 0; i < n; i++) { v[i] = r() % 200; if (i % 97 == 0) v[i] += 1000; }
    ll rep = 0, cs = 0, ys = 0, peaks = 0, big = -1, where = 0;
    for (int i = 0; i < n; i++) {
        c[i] = v[i];
        if (i >= 5) { int w[5]; for (int k = 0; k < 5; k++) w[k] = c[i - 5 + k]; nth_element(w, w + 2, w + 5); if (v[i] > w[2] + 80 || v[i] < w[2] - 80) { c[i] = w[2]; rep++; } }
        cs += c[i];
    }
    for (int i = 0; i < n; i++) { int s = 0, k = 0; for (int j = i - 2; j <= i + 2; j++) if (j >= 0 && j < n) { s += c[j]; k++; } y[i] = s / k; ys += y[i]; if (i >= 10 && y[i] >= big) { big = y[i]; where = i; } }
    for (int i = 1; i + 1 < n; i++) peaks += y[i - 1] < y[i] && y[i + 1] <= y[i];
    out("filter", {{"replaced", rep}, {"clean_sum", cs}, {"smooth_sum", ys}, {"peaks", peaks}, {"largest", big}, {"where", where}});
}
int main() { lakes(); cells(); bank(); calendar(); meetings(); league(); letters(); recurrence(); robot(); stock(); chains(); filter(); printf("}\n"); }
