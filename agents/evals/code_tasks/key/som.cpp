#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using Vec = std::array<double, 4>;
using Map = std::array<Vec, 40>;
constexpr int T = 10000;

std::vector<int> numbers(const char* name) {
    std::ifstream f(name);
    std::string head;
    std::getline(f, head);
    std::vector<int> v;
    for (int x; f >> x;) v.push_back(x);
    return v;
}

int grid2(int k, int b) {
    const int r = k / 5 - b / 5, c = k % 5 - b % 5;
    return r * r + c * c;
}

int best(const Map& W, const Vec& x) {
    int b = 0;
    double least = INFINITY;
    for (int k = 0; k < 40; k++) {
        double d = 0;
        for (int j = 0; j < 4; j++) d += (x[j] - W[k][j]) * (x[j] - W[k][j]);
        if (d < least) { least = d; b = k; }
    }
    return b;
}

Map train(const std::vector<Vec>& X, const std::vector<int>& start, const std::vector<int>& order, bool table) {
    Map W;
    for (int k = 0; k < 40; k++) W[k] = X[start[k]];
    for (int t = 0; t < T; t++) {
        const Vec& x = X[order[t]];
        const double u = t / double(T - 1), a = 0.5 * std::pow(0.01 / 0.5, u), s = 3 * std::pow(0.5 / 3, u);
        const int b = best(W, x);
        double h[66];                                        // the same number for all nodes at the same distance
        if (table) for (int d = 0; d < 66; d++) h[d] = a * std::exp(-d / (2 * s * s));
        for (int k = 0; k < 40; k++) {
            const double g = table ? h[grid2(k, b)] : a * std::exp(-grid2(k, b) / (2 * s * s));
            for (int j = 0; j < 4; j++) W[k][j] += g * (x[j] - W[k][j]);
        }
    }
    return W;
}

int main() {
    std::vector<Vec> X;
    std::vector<std::string> species;
    std::ifstream f("iris.csv");
    std::string line, cell;
    std::getline(f, line);
    while (std::getline(f, line)) {
        std::stringstream s(line);
        Vec v;
        for (double& x : v) { std::getline(s, cell, ','); x = std::stod(cell); }
        std::getline(s, cell, ',');
        X.push_back(v);
        species.push_back(cell);
    }
    const int n = int(X.size());
    for (int j = 0; j < 4; j++) {
        double m = 0, q = 0;
        for (const Vec& v : X) m += v[j] / n;
        for (const Vec& v : X) q += (v[j] - m) * (v[j] - m) / n;
        for (Vec& v : X) v[j] = (v[j] - m) / std::sqrt(q);
    }
    const auto start = numbers("start.csv"), order = numbers("order.csv");
    const Map A = train(X, start, order, false), W = train(X, start, order, true);
    double diff = 0, qe = 0, te = 0;
    for (int k = 0; k < 40; k++) for (int j = 0; j < 4; j++) diff = std::max(diff, std::abs(A[k][j] - W[k][j]));
    std::map<int, std::map<std::string, int>> in;
    std::ofstream nodes("nodes.csv");
    nodes << "flower,node\n";
    for (int i = 0; i < n; i++) {
        const int b = best(W, X[i]);
        int c = -1;
        double db = 0, least = INFINITY;
        for (int k = 0; k < 40; k++) {
            double d = 0;
            for (int j = 0; j < 4; j++) d += (X[i][j] - W[k][j]) * (X[i][j] - W[k][j]);
            if (k == b) db = d;
            else if (d < least) { least = d; c = k; }
        }
        qe += std::sqrt(db) / n;
        te += (std::abs(b / 5 - c / 5) > 1 || std::abs(b % 5 - c % 5) > 1) / double(n);
        in[b][species[i]]++;
        nodes << i << ',' << b << '\n';
    }
    int most = 0;
    for (const auto& [k, counts] : in) {
        int m = 0;
        for (const auto& [name, c] : counts) m = std::max(m, c);
        most += m;
    }
    FILE* w = std::fopen("weights.csv", "w");
    std::fprintf(w, "node,row,col,w1,w2,w3,w4\n");
    for (int k = 0; k < 40; k++) std::fprintf(w, "%d,%d,%d,%.15g,%.15g,%.15g,%.15g\n", k, k / 5, k % 5, W[k][0], W[k][1], W[k][2], W[k][3]);
    std::fclose(w);
    FILE* r = std::fopen("results.json", "w");
    std::fprintf(r, "{\"qe\": %.12g, \"te\": %.12g, \"nodes_used\": %d, \"purity\": %.12g, \"max_diff\": %.3g}\n", qe, te, int(in.size()), most / double(n), diff);
    std::fclose(r);
}
