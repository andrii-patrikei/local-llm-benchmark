#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

struct Flower {
    double v[4];
    std::string species;
};

static std::vector<std::string> splitCsv(const std::string& line) {
    std::vector<std::string> out;
    std::string cur;
    std::stringstream ss(line);
    while (std::getline(ss, cur, ',')) out.push_back(cur);
    return out;
}

int main() {
    // Read iris.csv
    std::ifstream in("iris.csv");
    if (!in) { std::cerr << "cannot open iris.csv\n"; return 1; }
    std::string line;
    std::getline(in, line); // header
    std::vector<Flower> flowers;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto parts = splitCsv(line);
        if (parts.size() < 5) continue;
        Flower f;
        for (int i = 0; i < 4; ++i) f.v[i] = std::stod(parts[i]);
        f.species = parts[4];
        flowers.push_back(f);
    }
    const int N = static_cast<int>(flowers.size());
    // Z-score (population std, divide by n)
    double mean[4] = {0, 0, 0, 0};
    for (auto &f : flowers) for (int d = 0; d < 4; ++d) mean[d] += f.v[d];
    for (int d = 0; d < 4; ++d) mean[d] /= N;
    double var[4] = {0, 0, 0, 0};
    for (auto &f : flowers) for (int d = 0; d < 4; ++d) {
        double diff = f.v[d] - mean[d];
        var[d] += diff * diff;
    }
    double sd[4];
    for (int d = 0; d < 4; ++d) sd[d] = std::sqrt(var[d] / N);
    std::vector<std::array<double,4>> z(N);
    for (int i = 0; i < N; ++i) for (int d = 0; d < 4; ++d) z[i][d] = (flowers[i].v[d] - mean[d]) / sd[d];

    // Read start.csv
    std::vector<int> start;
    {
        std::ifstream f("start.csv");
        if (!f) { std::cerr << "cannot open start.csv\n"; return 1; }
        std::getline(f, line);
        while (std::getline(f, line)) {
            if (!line.empty()) start.push_back(std::stoi(line));
        }
    }
    // Read order.csv
    std::vector<int> order;
    {
        std::ifstream f("order.csv");
        if (!f) { std::cerr << "cannot open order.csv\n"; return 1; }
        std::getline(f, line);
        while (std::getline(f, line)) {
            if (!line.empty()) order.push_back(std::stoi(line));
        }
    }
    const int cols = 5, K = 40;
    const int T = 10000;

    auto initWeights = [&]() {
        std::vector<std::array<double,4>> w(K);
        for (int k = 0; k < K; ++k) w[k] = z[start[k]];
        return w;
    };

    auto findBest = [&](const std::array<double,4>& x, const std::vector<std::array<double,4>>& w) -> int {
        int best = 0;
        double bestDist = 0;
        for (int k = 0; k < K; ++k) {
            double d = 0;
            for (int dim = 0; dim < 4; ++dim) { double diff = x[dim] - w[k][dim]; d += diff * diff; }
            if (k == 0 || d < bestDist) { best = k; bestDist = d; }
        }
        return best;
    };

    // Simple version
    std::vector<std::array<double,4>> wSimple = initWeights();
    for (int t = 0; t < T; ++t) {
        const auto &x = z[order[t]];
        int b = findBest(x, wSimple);
        int brow = b / cols, bcol = b % cols;
        double alpha = 0.5 * std::pow(0.01 / 0.5, static_cast<double>(t) / 9999.0);
        double sigma = 3.0 * std::pow(0.5 / 3.0, static_cast<double>(t) / 9999.0);
        for (int k = 0; k < K; ++k) {
            int r = k / cols, c = k % cols;
            double dr = static_cast<double>(r - brow);
            double dc = static_cast<double>(c - bcol);
            double d2 = dr * dr + dc * dc;
            double factor = alpha * std::exp(-d2 / (2.0 * sigma * sigma));
            for (int dim = 0; dim < 4; ++dim) {
                wSimple[k][dim] += factor * (x[dim] - wSimple[k][dim]);
            }
        }
    }

    // Fast version (OpenMP over independent nodes)
    std::vector<std::array<double,4>> wFast = initWeights();
    for (int t = 0; t < T; ++t) {
        const auto &x = z[order[t]];
        int b = findBest(x, wFast);
        int brow = b / cols, bcol = b % cols;
        double alpha = 0.5 * std::pow(0.01 / 0.5, static_cast<double>(t) / 9999.0);
        double sigma = 3.0 * std::pow(0.5 / 3.0, static_cast<double>(t) / 9999.0);
        #pragma omp parallel for
        for (int k = 0; k < K; ++k) {
            int r = k / cols, c = k % cols;
            double dr = static_cast<double>(r - brow);
            double dc = static_cast<double>(c - bcol);
            double d2 = dr * dr + dc * dc;
            double factor = alpha * std::exp(-d2 / (2.0 * sigma * sigma));
            for (int dim = 0; dim < 4; ++dim) {
                wFast[k][dim] += factor * (x[dim] - wFast[k][dim]);
            }
        }
    }

    double max_diff = 0.0;
    for (int k = 0; k < K; ++k) for (int dim = 0; dim < 4; ++dim) {
        double d = std::fabs(wSimple[k][dim] - wFast[k][dim]);
        if (d > max_diff) max_diff = d;
    }

    // Use final weights (fast version; identical within max_diff)
    const auto &w = wFast;

    // Best and second best per flower
    std::vector<int> bestNode(N), secondNode(N);
    double qeSum = 0.0;
    int teCount = 0;
    std::vector<int> used(K, 0);
    for (int i = 0; i < N; ++i) {
        double dist[40];
        for (int k = 0; k < K; ++k) {
            double d = 0;
            for (int dim = 0; dim < 4; ++dim) { double diff = z[i][dim] - w[k][dim]; d += diff * diff; }
            dist[k] = d;
        }
        int b1 = 0, b2 = -1;
        for (int k = 0; k < K; ++k) {
            if (k == 0 || dist[k] < dist[b1]) { b2 = b1; b1 = k; }
            else if (b2 == -1 || dist[k] < dist[b2]) { b2 = k; }
        }
        // The above loop may mishandle when b1 changes: recompute second properly
        // Simpler: find b1 then b2
        b1 = 0;
        for (int k = 1; k < K; ++k) if (dist[k] < dist[b1]) b1 = k;
        b2 = -1;
        for (int k = 0; k < K; ++k) {
            if (k == b1) continue;
            if (b2 == -1 || dist[k] < dist[b2]) b2 = k;
        }
        bestNode[i] = b1;
        secondNode[i] = b2;
        qeSum += std::sqrt(dist[b1]);
        used[b1] = 1;
        int r1 = b1 / cols, c1 = b1 % cols;
        int r2 = b2 / cols, c2 = b2 % cols;
        if (std::abs(r1 - r2) > 1 || std::abs(c1 - c2) > 1) ++teCount;
    }
    double qe = qeSum / N;
    double te = static_cast<double>(teCount) / N;
    int nodes_used = 0;
    for (int u : used) if (u) ++nodes_used;

    // Purity
    // For each node, count per species; purity = sum of max counts / N
    int correct = 0;
    for (int k = 0; k < K; ++k) {
        std::vector<std::string> speciesList;
        std::vector<int> counts;
        for (int i = 0; i < N; ++i) if (bestNode[i] == k) {
            auto it = std::find(speciesList.begin(), speciesList.end(), flowers[i].species);
            if (it == speciesList.end()) { speciesList.push_back(flowers[i].species); counts.push_back(1); }
            else counts[static_cast<size_t>(std::distance(speciesList.begin(), it))] += 1;
        }
        if (!counts.empty()) correct += *std::max_element(counts.begin(), counts.end());
    }
    double purity = static_cast<double>(correct) / N;

    // weights.csv
    {
        std::ofstream out("weights.csv");
        out << "node,row,col,w1,w2,w3,w4\n";
        out << std::setprecision(15);
        for (int k = 0; k < K; ++k) {
            out << k << ',' << (k / cols) << ',' << (k % cols);
            for (int dim = 0; dim < 4; ++dim) out << ',' << w[k][dim];
            out << '\n';
        }
    }
    {
        std::ofstream out("nodes.csv");
        out << "flower,node\n";
        for (int i = 0; i < N; ++i) out << i << ',' << bestNode[i] << '\n';
    }
    {
        std::ofstream out("results.json");
        out << std::setprecision(15);
        out << "{\"qe\": " << qe << ", \"te\": " << te << ", \"nodes_used\": " << nodes_used
            << ", \"purity\": " << purity << ", \"max_diff\": " << max_diff << "}\n";
    }
    return 0;
}
