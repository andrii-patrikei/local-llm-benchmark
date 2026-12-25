#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int NUM_FLOWERS = 150;
constexpr int NUM_FEATURES = 4;
constexpr int ROWS = 8;
constexpr int COLS = 5;
constexpr int NUM_NODES = 40;
constexpr int NUM_STEPS = 10000;

std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> parts;
    std::stringstream ss(line);
    std::string token;
    while (std::getline(ss, token, ',')) {
        parts.push_back(token);
    }
    return parts;
}

std::string stripQuotes(const std::string& s) {
    std::string out = s;
    if (out.size() >= 2 && out.front() == '"' && out.back() == '"') {
        out = out.substr(1, out.size() - 2);
    }
    return out;
}

int findBestNode(const double weights[NUM_NODES][NUM_FEATURES],
                 const double x[NUM_FEATURES]) {
    int best = 0;
    double bestDist = 0.0;
    for (int k = 0; k < NUM_NODES; ++k) {
        double d = 0.0;
        for (int j = 0; j < NUM_FEATURES; ++j) {
            double diff = x[j] - weights[k][j];
            d += diff * diff;
        }
        if (k == 0 || d < bestDist) {
            best = k;
            bestDist = d;
        }
    }
    return best;
}

// Simple version: plain loops, alpha/sigma recomputed each step.
void trainSimple(const double data[NUM_FLOWERS][NUM_FEATURES],
                 const std::vector<int>& start,
                 const std::vector<int>& order,
                 double weights[NUM_NODES][NUM_FEATURES]) {
    for (int k = 0; k < NUM_NODES; ++k) {
        for (int j = 0; j < NUM_FEATURES; ++j) {
            weights[k][j] = data[start[k]][j];
        }
    }
    for (int t = 0; t < NUM_STEPS; ++t) {
        const double* x = data[order[t]];
        int b = findBestNode(weights, x);
        int brow = b / COLS;
        int bcol = b % COLS;
        double frac = static_cast<double>(t) / 9999.0;
        double alpha = 0.5 * std::pow(0.01 / 0.5, frac);
        double sigma = 3.0 * std::pow(0.5 / 3.0, frac);
        for (int k = 0; k < NUM_NODES; ++k) {
            int row = k / COLS;
            int col = k % COLS;
            int dr = row - brow;
            int dc = col - bcol;
            double d2 = static_cast<double>(dr * dr + dc * dc);
            double factor = alpha * std::exp(-d2 / (2.0 * sigma * sigma));
            for (int j = 0; j < NUM_FEATURES; ++j) {
                weights[k][j] += factor * (x[j] - weights[k][j]);
            }
        }
    }
}

// Fast version: precomputed alpha/sigma and a Gaussian lookup table
// indexed by squared grid distance; node updates are parallelised
// with OpenMP (each node update is independent).
void trainFast(const double data[NUM_FLOWERS][NUM_FEATURES],
               const std::vector<int>& start,
               const std::vector<int>& order,
               double weights[NUM_NODES][NUM_FEATURES]) {
    for (int k = 0; k < NUM_NODES; ++k) {
        for (int j = 0; j < NUM_FEATURES; ++j) {
            weights[k][j] = data[start[k]][j];
        }
    }
    double alphas[NUM_STEPS];
    double sigmas[NUM_STEPS];
    for (int t = 0; t < NUM_STEPS; ++t) {
        double frac = static_cast<double>(t) / 9999.0;
        alphas[t] = 0.5 * std::pow(0.01 / 0.5, frac);
        sigmas[t] = 3.0 * std::pow(0.5 / 3.0, frac);
    }
    // Max squared grid distance: 7^2 + 4^2 = 65.
    double gauss[66];
    for (int t = 0; t < NUM_STEPS; ++t) {
        double sigma = sigmas[t];
        double denom = 2.0 * sigma * sigma;
        for (int d2 = 0; d2 <= 65; ++d2) {
            gauss[d2] = std::exp(-static_cast<double>(d2) / denom);
        }
        const double* x = data[order[t]];
        int b = findBestNode(weights, x);
        int brow = b / COLS;
        int bcol = b % COLS;
        double alpha = alphas[t];
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < NUM_NODES; ++k) {
            int row = k / COLS;
            int col = k % COLS;
            int dr = row - brow;
            int dc = col - bcol;
            int d2 = dr * dr + dc * dc;
            double factor = alpha * gauss[d2];
            for (int j = 0; j < NUM_FEATURES; ++j) {
                weights[k][j] += factor * (x[j] - weights[k][j]);
            }
        }
    }
}

} // namespace

int main() {
    // Read iris.csv
    std::vector<std::vector<double>> raw(NUM_FLOWERS, std::vector<double>(NUM_FEATURES));
    std::vector<std::string> species(NUM_FLOWERS);
    {
        std::ifstream in("iris.csv");
        if (!in) { std::cerr << "cannot open iris.csv\n"; return 1; }
        std::string line;
        std::getline(in, line); // header
        int idx = 0;
        while (std::getline(in, line) && idx < NUM_FLOWERS) {
            if (line.empty()) continue;
            auto parts = split(line);
            for (int j = 0; j < NUM_FEATURES; ++j) {
                raw[idx][j] = std::stod(parts[j]);
            }
            species[idx] = stripQuotes(parts[4]);
            ++idx;
        }
        if (idx != NUM_FLOWERS) { std::cerr << "iris.csv row count mismatch\n"; return 1; }
    }
    // Z-score, dividing by n (population standard deviation)
    double data[NUM_FLOWERS][NUM_FEATURES];
    for (int j = 0; j < NUM_FEATURES; ++j) {
        double mean = 0.0;
        for (int i = 0; i < NUM_FLOWERS; ++i) mean += raw[i][j];
        mean /= NUM_FLOWERS;
        double var = 0.0;
        for (int i = 0; i < NUM_FLOWERS; ++i) {
            double diff = raw[i][j] - mean;
            var += diff * diff;
        }
        var /= NUM_FLOWERS;
        double sd = std::sqrt(var);
        for (int i = 0; i < NUM_FLOWERS; ++i) {
            data[i][j] = (raw[i][j] - mean) / sd;
        }
    }
    // Read start.csv
    std::vector<int> start;
    {
        std::ifstream in("start.csv");
        if (!in) { std::cerr << "cannot open start.csv\n"; return 1; }
        std::string line;
        std::getline(in, line); // header
        while (std::getline(in, line)) {
            if (!line.empty()) start.push_back(std::stoi(line));
        }
        if (start.size() != static_cast<std::size_t>(NUM_NODES)) {
            std::cerr << "start.csv row count mismatch\n"; return 1;
        }
    }
    // Read order.csv
    std::vector<int> order;
    {
        std::ifstream in("order.csv");
        if (!in) { std::cerr << "cannot open order.csv\n"; return 1; }
        std::string line;
        std::getline(in, line); // header
        while (std::getline(in, line)) {
            if (!line.empty()) order.push_back(std::stoi(line));
        }
        if (order.size() != static_cast<std::size_t>(NUM_STEPS)) {
            std::cerr << "order.csv row count mismatch\n"; return 1;
        }
    }

    double wSimple[NUM_NODES][NUM_FEATURES];
    double wFast[NUM_NODES][NUM_FEATURES];
    trainSimple(data, start, order, wSimple);
    trainFast(data, start, order, wFast);

    double maxDiff = 0.0;
    for (int k = 0; k < NUM_NODES; ++k) {
        for (int j = 0; j < NUM_FEATURES; ++j) {
            double d = std::fabs(wSimple[k][j] - wFast[k][j]);
            if (d > maxDiff) maxDiff = d;
        }
    }

    // Metrics with the final (simple) weights.
    std::vector<int> bestNode(NUM_FLOWERS);
    double qeSum = 0.0;
    int teCount = 0;
    bool used[NUM_NODES] = {};
    for (int i = 0; i < NUM_FLOWERS; ++i) {
        double dists[NUM_NODES];
        for (int k = 0; k < NUM_NODES; ++k) {
            double d = 0.0;
            for (int j = 0; j < NUM_FEATURES; ++j) {
                double diff = data[i][j] - wSimple[k][j];
                d += diff * diff;
            }
            dists[k] = d;
        }
        int best = 0;
        for (int k = 1; k < NUM_NODES; ++k) {
            if (dists[k] < dists[best]) best = k;
        }
        int second = -1;
        for (int k = 0; k < NUM_NODES; ++k) {
            if (k == best) continue;
            if (second == -1 || dists[k] < dists[second]) second = k;
        }
        bestNode[i] = best;
        used[best] = true;
        qeSum += std::sqrt(dists[best]);
        int dr = std::abs((best / COLS) - (second / COLS));
        int dc = std::abs((best % COLS) - (second % COLS));
        if (!(dr <= 1 && dc <= 1)) ++teCount;
    }
    double qe = qeSum / NUM_FLOWERS;
    double te = static_cast<double>(teCount) / NUM_FLOWERS;
    int nodesUsed = 0;
    for (int k = 0; k < NUM_NODES; ++k) if (used[k]) ++nodesUsed;

    // Purity: per node, count of the most frequent species (ties: only
    // one of the tied species counts, which is the max count anyway).
    int purityCount = 0;
    for (int k = 0; k < NUM_NODES; ++k) {
        int counts[3] = {0, 0, 0};
        for (int i = 0; i < NUM_FLOWERS; ++i) {
            if (bestNode[i] != k) continue;
            if (species[i] == "setosa") counts[0]++;
            else if (species[i] == "versicolor") counts[1]++;
            else if (species[i] == "virginica") counts[2]++;
        }
        int mx = counts[0];
        if (counts[1] > mx) mx = counts[1];
        if (counts[2] > mx) mx = counts[2];
        purityCount += mx;
    }
    double purity = static_cast<double>(purityCount) / NUM_FLOWERS;

    {
        std::ofstream out("weights.csv");
        out << "node,row,col,w1,w2,w3,w4\n";
        out << std::setprecision(15);
        for (int k = 0; k < NUM_NODES; ++k) {
            out << k << ',' << (k / COLS) << ',' << (k % COLS);
            for (int j = 0; j < NUM_FEATURES; ++j) out << ',' << wSimple[k][j];
            out << '\n';
        }
    }
    {
        std::ofstream out("nodes.csv");
        out << "flower,node\n";
        for (int i = 0; i < NUM_FLOWERS; ++i) out << i << ',' << bestNode[i] << '\n';
    }
    {
        std::ofstream out("results.json");
        out << std::setprecision(15);
        out << "{\"qe\": " << qe << ", \"te\": " << te
            << ", \"nodes_used\": " << nodesUsed
            << ", \"purity\": " << purity
            << ", \"max_diff\": " << maxDiff << "}\n";
    }
    return 0;
}
