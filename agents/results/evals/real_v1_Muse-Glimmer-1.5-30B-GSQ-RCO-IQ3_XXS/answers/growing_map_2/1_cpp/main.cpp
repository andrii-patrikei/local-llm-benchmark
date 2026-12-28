#include <bits/stdc++.h>
using namespace std;

int main() {
    // Read digits.csv, skip header, first 64 columns.
    vector<array<double,64>> pics;
    pics.reserve(600);
    ifstream in("digits.csv");
    string line;
    if (!getline(in, line)) return 1;
    while (getline(in, line)) {
        if (line.empty()) continue;
        stringstream ss(line);
        string tok;
        array<double,64> p{};
        int k = 0;
        while (k < 64 && getline(ss, tok, ',')) {
            p[k++] = stod(tok);
        }
        if (k == 64) pics.push_back(p);
    }
    int P = pics.size();
    cerr << "pics=" << P << "\n";
    if (P != 600) return 1;

    auto train_stage = [&](vector<array<double,64>> &map, int n, int R, double a, double b) -> long long {
        long long work = 0;
        int N = n * n;
        vector<array<double,64>> newmap(N);
        vector<int> winner(P);
        vector<double> dist2grid(N); // per node? computed per picture
        // Precompute row/col
        vector<int> rows(N), cols(N);
        for (int i = 0; i < N; ++i) { rows[i] = i / n; cols[i] = i % n; }
        for (int t = 0; t < R; ++t) {
            double s = (R == 1) ? a : a + (b - a) * (double)t / (double)(R - 1);
            // winners
            for (int pi = 0; pi < P; ++pi) {
                int best = 0;
                double bestd = numeric_limits<double>::infinity();
                for (int ni = 0; ni < N; ++ni) {
                    double d = 0;
                    for (int d_ = 0; d_ < 64; ++d_) {
                        double diff = pics[pi][d_] - map[ni][d_];
                        d += diff * diff;
                    }
                    if (d < bestd) { bestd = d; best = ni; } // strict < keeps smaller on tie
                }
                winner[pi] = best;
            }
            work += (long long)P * N;
            // simultaneous update: newmap from old winners
            for (int ni = 0; ni < N; ++ni) {
                array<double,64> sum{};
                sum.fill(0.0);
                double wsum = 0.0;
                for (int pi = 0; pi < P; ++pi) {
                    int w = winner[pi];
                    double dr = (double)rows[ni] - rows[w];
                    double dc = (double)cols[ni] - cols[w];
                    double d2 = dr*dr + dc*dc;
                    double wt = exp(-d2 / (2.0 * s * s));
                    wsum += wt;
                    for (int d_ = 0; d_ < 64; ++d_) sum[d_] += wt * pics[pi][d_];
                }
                for (int d_ = 0; d_ < 64; ++d_) newmap[ni][d_] = sum[d_] / wsum;
            }
            map.swap(newmap);
        }
        return work;
    };

    auto init_map = [&](int n) {
        int N = n * n;
        vector<array<double,64>> m(N);
        for (int i = 0; i < N; ++i) m[i] = pics[(int)((long long)i * 600 / N)];
        return m;
    };

    auto grow = [&](const vector<array<double,64>> &old, int oldn, int newn) {
        vector<array<double,64>> m(newn * newn);
        for (int r = 0; r < newn; ++r)
            for (int c = 0; c < newn; ++c)
                m[r * newn + c] = old[(r/2) * oldn + (c/2)];
        return m;
    };

    auto evaluate = [&](const vector<array<double,64>> &map, int n) -> pair<double,int> {
        int N = n * n;
        vector<int> cnt(N, 0);
        double total = 0.0;
        for (int pi = 0; pi < P; ++pi) {
            int best = 0; double bestd = numeric_limits<double>::infinity();
            for (int ni = 0; ni < N; ++ni) {
                double d = 0;
                for (int d_ = 0; d_ < 64; ++d_) { double diff = pics[pi][d_] - map[ni][d_]; d += diff*diff; }
                if (d < bestd) { bestd = d; best = ni; }
            }
            cnt[best]++;
            total += sqrt(bestd);
        }
        int empty = 0;
        for (int c : cnt) if (c == 0) ++empty;
        return {total / P, empty};
    };

    // Normal
    auto map_normal = init_map(16);
    long long work_normal = train_stage(map_normal, 16, 40, 8.0, 0.5);
    auto [err_normal, empty_normal] = evaluate(map_normal, 16);

    // Growing
    auto map_g = init_map(4);
    long long work_growing = train_stage(map_g, 4, 10, 2.0, 0.5);
    map_g = grow(map_g, 4, 8);
    work_growing += train_stage(map_g, 8, 10, 2.0, 0.5);
    map_g = grow(map_g, 8, 16);
    work_growing += train_stage(map_g, 16, 10, 2.0, 0.5);
    auto [err_growing, empty_growing] = evaluate(map_g, 16);

    // Rival
    auto map_rival = init_map(16);
    long long work_rival = train_stage(map_rival, 16, 13, 8.0, 0.5);
    auto [err_rival, empty_rival] = evaluate(map_rival, 16);

    ofstream out("results.json");
    out << "{\n";
    out << "  \"work_normal\": " << work_normal << ",\n";
    out << "  \"work_growing\": " << work_growing << ",\n";
    out << "  \"work_rival\": " << work_rival << ",\n";
    out << std::setprecision(17) << std::fixed;
    out << "  \"error_normal\": " << err_normal << ",\n";
    out << "  \"error_growing\": " << err_growing << ",\n";
    out << "  \"error_rival\": " << err_rival << ",\n";
    out << std::defaultfloat;
    out << "  \"empty_normal\": " << empty_normal << ",\n";
    out << "  \"empty_growing\": " << empty_growing << ",\n";
    out << "  \"empty_rival\": " << empty_rival << "\n";
    out << "}\n";
    cerr << "normal work=" << work_normal << " err=" << err_normal << " empty=" << empty_normal << "\n";
    cerr << "growing work=" << work_growing << " err=" << err_growing << " empty=" << empty_growing << "\n";
    cerr << "rival work=" << work_rival << " err=" << err_rival << " empty=" << empty_rival << "\n";
    return 0;
}
