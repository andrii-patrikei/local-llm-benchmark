#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <omp.h>

static std::string trim(const std::string& s) {
    std::string t;
    for (char c : s) {
        if (c != '"' && c != '\r') t += c;
    }
    return t;
}

static std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> parts;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) parts.push_back(trim(tok));
    return parts;
}

int main() {
    // Read iris.csv
    std::ifstream in("iris.csv");
    if (!in) { std::cerr << "cannot open iris.csv\n"; return 1; }
    std::string line;
    std::getline(in, line); // header
    std::vector<std::vector<double>> data;
    std::vector<std::string> species;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto p = split(line);
        if (p.size() != 5) continue;
        std::vector<double> row;
        for (int i = 0; i < 4; ++i) row.push_back(std::stod(p[i]));
        data.push_back(row);
        species.push_back(p[4]);
    }
    const int N = static_cast<int>(data.size());
    const int D = 4;
    // Z-score (population std, divide by n)
    std::vector<double> mean(D, 0.0), sd(D, 0.0);
    for (int j = 0; j < D; ++j) {
        double s = 0.0;
        for (int i = 0; i < N; ++i) s += data[i][j];
        mean[j] = s / N;
        double v = 0.0;
        for (int i = 0; i < N; ++i) {
            double d = data[i][j] - mean[j];
            v += d * d;
        }
        sd[j] = std::sqrt(v / N);
    }
    std::vector<std::vector<double>> z(N, std::vector<double>(D));
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < D; ++j)
            z[i][j] = (data[i][j] - mean[j]) / sd[j];

    // start.csv
    std::vector<int> start;
    {
        std::ifstream f("start.csv");
        std::string l; std::getline(f, l);
        while (std::getline(f, l)) {
            if (!l.empty()) start.push_back(std::stoi(trim(l)));
        }
    }
    // order.csv
    std::vector<int> order;
    {
        std::ifstream f("order.csv");
        std::string l; std::getline(f, l);
        while (std::getline(f, l)) {
            if (!l.empty()) order.push_back(std::stoi(trim(l)));
        }
    }
    const int COLS = 5, K = 40, T = 10000;

    auto train_simple = [&]() {
        std::vector<std::vector<double>> w(K, std::vector<double>(D));
        for (int k = 0; k < K; ++k) w[k] = z[start[k]];
        for (int t = 0; t < T; ++t) {
            const std::vector<double>& x = z[order[t]];
            int best = 0; double bestd = 0.0;
            for (int k = 0; k < K; ++k) {
                double d = 0.0;
                for (int j = 0; j < D; ++j) { double diff = x[j] - w[k][j]; d += diff * diff; }
                if (k == 0 || d < bestd) { bestd = d; best = k; }
            }
            double frac = static_cast<double>(t) / 9999.0;
            double alpha = 0.5 * std::pow(0.01 / 0.5, frac);
            double sigma = 3.0 * std::pow(0.5 / 3.0, frac);
            int br = best / COLS, bc = best % COLS;
            for (int k = 0; k < K; ++k) {
                int dr = k / COLS - br, dc = k % COLS - bc;
                double d2 = static_cast<double>(dr * dr + dc * dc);
                double h = std::exp(-d2 / (2.0 * sigma * sigma));
                double coeff = alpha * h;
                for (int j = 0; j < D; ++j) w[k][j] += coeff * (x[j] - w[k][j]);
            }
        }
        return w;
    };

    auto train_fast = [&]() {
        std::vector<std::vector<double>> w(K, std::vector<double>(D));
        for (int k = 0; k < K; ++k) w[k] = z[start[k]];
        for (int t = 0; t < T; ++t) {
            const std::vector<double>& x = z[order[t]];
            int best = 0; double bestd = 0.0;
            // BMU search parallel with reduction-like handling: compute per-thread local best then combine
            int best_local = -1; double bestd_local = 0.0;
            #pragma omp parallel
            {
                int lb = -1; double ld = 0.0;
                #pragma omp for schedule(static)
                for (int k = 0; k < K; ++k) {
                    double d = 0.0;
                    for (int j = 0; j < D; ++j) { double diff = x[j] - w[k][j]; d += diff * diff; }
                    if (lb < 0 || d < ld || (d == ld && k < lb)) { lb = k; ld = d; }
                }
                #pragma omp critical
                {
                    if (best_local < 0 || ld < bestd_local || (ld == bestd_local && lb < best_local)) {
                        best_local = lb; bestd_local = ld;
                    }
                }
            }
            best = best_local; bestd = bestd_local;
            (void)bestd;
            double frac = static_cast<double>(t) / 9999.0;
            double alpha = 0.5 * std::pow(0.01 / 0.5, frac);
            double sigma = 3.0 * std::pow(0.5 / 3.0, frac);
            int br = best / COLS, bc = best % COLS;
            #pragma omp parallel for schedule(static)
            for (int k = 0; k < K; ++k) {
                int dr = k / COLS - br, dc = k % COLS - bc;
                double d2 = static_cast<double>(dr * dr + dc * dc);
                double h = std::exp(-d2 / (2.0 * sigma * sigma));
                double coeff = alpha * h;
                for (int j = 0; j < D; ++j) w[k][j] += coeff * (x[j] - w[k][j]);
            }
        }
        return w;
    };

    auto w_simple = train_simple();
    auto w_fast = train_fast();
    double max_diff = 0.0;
    for (int k = 0; k < K; ++k)
        for (int j = 0; j < D; ++j) {
            double d = std::fabs(w_simple[k][j] - w_fast[k][j]);
            if (d > max_diff) max_diff = d;
        }
    auto w = w_fast;

    // BMU for each flower
    std::vector<int> bmu(N, 0), second(N, 0);
    std::vector<double> dist_best(N, 0.0);
    for (int i = 0; i < N; ++i) {
        double bd = 0.0, sd2 = 0.0; int b = 0, s = -1;
        for (int k = 0; k < K; ++k) {
            double d = 0.0;
            for (int j = 0; j < D; ++j) { double diff = z[i][j] - w[k][j]; d += diff * diff; }
            if (k == 0 || d < bd) { bd = d; b = k; }
        }
        for (int k = 0; k < K; ++k) {
            if (k == b) continue;
            double d = 0.0;
            for (int j = 0; j < D; ++j) { double diff = z[i][j] - w[k][j]; d += diff * diff; }
            if (s < 0 || d < sd2) { sd2 = d; s = k; }
        }
        bmu[i] = b; second[i] = s; dist_best[i] = std::sqrt(bd);
    }
    double qe = 0.0;
    for (double d : dist_best) qe += d;
    qe /= N;
    int te_count = 0;
    for (int i = 0; i < N; ++i) {
        int dr = std::abs(bmu[i] / COLS - second[i] / COLS);
        int dc = std::abs(bmu[i] % COLS - second[i] % COLS);
        if (dr > 1 || dc > 1) ++te_count;
    }
    double te = static_cast<double>(te_count) / N;
    // nodes_used
    std::vector<int> used(K, 0);
    for (int b : bmu) used[b] = 1;
    int nodes_used = 0;
    for (int u : used) nodes_used += u;
    // purity: per node max frequency (tie: only one counts -> max)
    int correct = 0;
    for (int k = 0; k < K; ++k) {
        // count species among flowers assigned to k
        std::vector<std::string> uniq;
        for (int i = 0; i < N; ++i) if (bmu[i] == k) {
            bool found = false;
            for (auto& u : uniq) if (u == species[i]) found = true;
            if (!found) uniq.push_back(species[i]);
        }
        int mx = 0;
        for (auto& u : uniq) {
            int c = 0;
            for (int i = 0; i < N; ++i) if (bmu[i] == k && species[i] == u) ++c;
            if (c > mx) mx = c;
        }
        correct += mx;
    }
    double purity = static_cast<double>(correct) / N;

    {
        std::ofstream out("weights.csv");
        out << "node,row,col,w1,w2,w3,w4\n";
        out << std::setprecision(17) << std::fixed;
        // fixed with 17 decimals gives >=12 sig digits; use this for safety
        for (int k = 0; k < K; ++k) {
            out << k << "," << (k / COLS) << "," << (k % COLS);
            for (int j = 0; j < D; ++j) out << "," << w[k][j];
            out << "\n";
        }
    }
    {
        std::ofstream out("nodes.csv");
        out << "flower,node\n";
        for (int i = 0; i < N; ++i) out << i << "," << bmu[i] << "\n";
    }
    {
        std::ofstream out("results.json");
        out << std::setprecision(17) << std::fixed;
        out << "{\"qe\": " << qe << ", \"te\": " << te << ", \"nodes_used\": " << nodes_used
            << ", \"purity\": " << purity << ", \"max_diff\": " << max_diff << "}\n";
    }
    return 0;
}
