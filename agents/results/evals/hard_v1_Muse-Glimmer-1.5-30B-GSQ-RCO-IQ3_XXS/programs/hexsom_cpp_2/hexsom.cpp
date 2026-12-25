#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

int main() {
    const int nRows = 1500;
    const int dim = 5;
    const int nCols = 12;
    const int nNodes = 120;
    const int nRounds = 60;

    // Read states.csv
    std::vector<std::vector<double>> data(nRows, std::vector<double>(dim));
    {
        std::ifstream in("states.csv");
        if (!in) {
            std::cerr << "cannot open states.csv\n";
            return 1;
        }
        std::string line;
        if (!std::getline(in, line)) return 1;
        int idx = 0;
        while (idx < nRows && std::getline(in, line)) {
            if (line.empty()) continue;
            std::stringstream ss(line);
            std::string tok;
            int j = 0;
            while (j < dim && std::getline(ss, tok, ',')) {
                data[idx][j] = std::stod(tok);
                ++j;
            }
            ++idx;
        }
    }
    // Read start_nodes.csv
    std::vector<int> start(nNodes);
    {
        std::ifstream in("start_nodes.csv");
        if (!in) {
            std::cerr << "cannot open start_nodes.csv\n";
            return 1;
        }
        std::string line;
        if (!std::getline(in, line)) return 1;
        int idx = 0;
        while (idx < nNodes && std::getline(in, line)) {
            if (line.empty()) continue;
            start[idx] = std::stoi(line);
            ++idx;
        }
    }
    // Z-score
    std::vector<double> mean(dim, 0.0), sd(dim, 0.0);
    for (int j = 0; j < dim; ++j) {
        double s = 0.0;
        for (int i = 0; i < nRows; ++i) s += data[i][j];
        mean[j] = s / nRows;
        double var = 0.0;
        for (int i = 0; i < nRows; ++i) {
            double d = data[i][j] - mean[j];
            var += d * d;
        }
        var /= nRows;
        sd[j] = std::sqrt(var);
    }
    std::vector<std::vector<double>> x(nRows, std::vector<double>(dim));
    for (int i = 0; i < nRows; ++i)
        for (int j = 0; j < dim; ++j)
            x[i][j] = (data[i][j] - mean[j]) / sd[j];

    // Node positions
    const double sqrt3 = std::sqrt(3.0);
    std::vector<double> px(nNodes), py(nNodes);
    for (int k = 0; k < nNodes; ++k) {
        int r = k / nCols;
        int c = k % nCols;
        px[k] = c + 0.5 * (r % 2);
        py[k] = r * sqrt3 / 2.0;
    }
    const double periodX = 12.0;
    const double periodY = 10.0 * sqrt3 / 2.0;

    // Distance matrix (toroidal)
    std::vector<std::vector<double>> dist(nNodes, std::vector<double>(nNodes));
    for (int a = 0; a < nNodes; ++a) {
        for (int b = 0; b < nNodes; ++b) {
            double best = std::numeric_limits<double>::infinity();
            for (int mx = -2; mx <= 2; ++mx) {
                for (int my = -2; my <= 2; ++my) {
                    double dx = px[b] + mx * periodX - px[a];
                    double dy = py[b] + my * periodY - py[a];
                    double d = std::sqrt(dx * dx + dy * dy);
                    if (d < best) best = d;
                }
            }
            dist[a][b] = best;
        }
    }
    // Neighbour matrix
    std::vector<std::vector<bool>> neigh(nNodes, std::vector<bool>(nNodes, false));
    for (int a = 0; a < nNodes; ++a)
        for (int b = 0; b < nNodes; ++b)
            if (a != b && dist[a][b] <= 1.0 + 1e-9)
                neigh[a][b] = true;

    // Initial weights
    std::vector<std::vector<double>> w(nNodes, std::vector<double>(dim));
    for (int k = 0; k < nNodes; ++k)
        w[k] = x[start[k]];

    std::vector<int> bmu(nRows);

    // Training
    for (int t = 0; t < nRounds; ++t) {
        double sigma = 4.0 * std::pow(0.5 / 4.0, static_cast<double>(t) / 59.0);
        // BMU for every row
#pragma omp parallel for
        for (int i = 0; i < nRows; ++i) {
            double bestDist = std::numeric_limits<double>::infinity();
            int best = 0;
            for (int k = 0; k < nNodes; ++k) {
                double sq = 0.0;
                for (int j = 0; j < dim; ++j) {
                    double d = x[i][j] - w[k][j];
                    sq += d * d;
                }
                double d = std::sqrt(sq);
                if (d < bestDist) {
                    bestDist = d;
                    best = k;
                }
            }
            bmu[i] = best;
        }
        // Simultaneous update
        std::vector<std::vector<double>> newW(nNodes, std::vector<double>(dim, 0.0));
#pragma omp parallel for
        for (int k = 0; k < nNodes; ++k) {
            double sumH = 0.0;
            std::vector<double> sum(dim, 0.0);
            for (int i = 0; i < nRows; ++i) {
                double D = dist[k][bmu[i]];
                double h = std::exp(-(D * D) / (2.0 * sigma * sigma));
                sumH += h;
                for (int j = 0; j < dim; ++j) sum[j] += h * x[i][j];
            }
            for (int j = 0; j < dim; ++j) newW[k][j] = sum[j] / sumH;
        }
        w = newW;
    }

    // Final BMU and second best
    std::vector<int> bestNode(nRows);
    std::vector<int> secondNode(nRows);
    double qeSum = 0.0;
    int teCount = 0;
    std::vector<bool> used(nNodes, false);
    for (int i = 0; i < nRows; ++i) {
        double bestDist = std::numeric_limits<double>::infinity();
        double secondDist = std::numeric_limits<double>::infinity();
        int best = 0;
        int second = -1;
        for (int k = 0; k < nNodes; ++k) {
            double sq = 0.0;
            for (int j = 0; j < dim; ++j) {
                double d = x[i][j] - w[k][j];
                sq += d * d;
            }
            double d = std::sqrt(sq);
            if (d < bestDist) {
                secondDist = bestDist;
                second = best;
                bestDist = d;
                best = k;
            } else if (d < secondDist) {
                secondDist = d;
                second = k;
            }
        }
        // Note: the above handles ties by lower number for best,
        // but second-best tie handling: need strict <, which keeps earlier.
        // However when a new best is found, previous best becomes second,
        // which is correct. If equal distance to best, it goes to second branch
        // only if < secondDist; first such encountered is kept.
        bestNode[i] = best;
        secondNode[i] = second;
        qeSum += bestDist;
        used[best] = true;
        if (!neigh[best][second]) ++teCount;
    }
    double qe = qeSum / nRows;
    double te = static_cast<double>(teCount) / nRows;
    int nodesUsed = 0;
    for (bool u : used) if (u) ++nodesUsed;

    // u per node
    std::vector<double> uval(nNodes, 0.0);
    for (int k = 0; k < nNodes; ++k) {
        double s = 0.0;
        int cnt = 0;
        for (int nb = 0; nb < nNodes; ++nb) {
            if (neigh[k][nb]) {
                double sq = 0.0;
                for (int j = 0; j < dim; ++j) {
                    double d = w[k][j] - w[nb][j];
                    sq += d * d;
                }
                s += std::sqrt(sq);
                ++cnt;
            }
        }
        uval[k] = (cnt > 0) ? s / cnt : 0.0;
    }

    // Clustering: agglomerative
    std::vector<std::vector<int>> groups;
    for (int k = 0; k < nNodes; ++k) groups.push_back(std::vector<int>{k});
    double lastCost = 0.0;
    while (groups.size() > 6) {
        // Precompute means
        int g = static_cast<int>(groups.size());
        std::vector<std::vector<double>> means(g, std::vector<double>(dim, 0.0));
        for (int gi = 0; gi < g; ++gi) {
            for (int node : groups[gi])
                for (int j = 0; j < dim; ++j) means[gi][j] += w[node][j];
            double A = static_cast<double>(groups[gi].size());
            for (int j = 0; j < dim; ++j) means[gi][j] /= A;
        }
        double bestCost = std::numeric_limits<double>::infinity();
        int bi = -1, bj = -1;
        for (int i = 0; i < g; ++i) {
            for (int j = i + 1; j < g; ++j) {
                bool touch = false;
                for (int a : groups[i]) {
                    for (int b : groups[j]) {
                        if (neigh[a][b]) { touch = true; break; }
                    }
                    if (touch) break;
                }
                if (!touch) continue;
                double A = static_cast<double>(groups[i].size());
                double B = static_cast<double>(groups[j].size());
                double sq = 0.0;
                for (int d = 0; d < dim; ++d) {
                    double diff = means[i][d] - means[j][d];
                    sq += diff * diff;
                }
                double cost = A * B / (A + B) * sq;
                if (cost < bestCost) {
                    bestCost = cost;
                    bi = i;
                    bj = j;
                }
            }
        }
        // Merge bj into bi
        for (int node : groups[bj]) groups[bi].push_back(node);
        groups.erase(groups.begin() + bj);
        lastCost = bestCost;
    }
    // Number groups by smallest node
    std::vector<std::vector<int>> sortedGroups = groups;
    for (auto &gr : sortedGroups) {
        // min node is first element after sorting? Compute min.
        int mn = gr[0];
        for (int v : gr) if (v < mn) mn = v;
        // store min temporarily in first? Instead sort groups by min
    }
    std::vector<int> groupMin(sortedGroups.size());
    for (size_t i = 0; i < sortedGroups.size(); ++i) {
        int mn = sortedGroups[i][0];
        for (int v : sortedGroups[i]) if (v < mn) mn = v;
        groupMin[i] = mn;
    }
    // sort indices by groupMin
    std::vector<int> order(sortedGroups.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
    // simple insertion sort
    for (size_t i = 1; i < order.size(); ++i) {
        int key = order[i];
        size_t j = i;
        while (j > 0 && groupMin[order[j - 1]] > groupMin[key]) {
            order[j] = order[j - 1];
            --j;
        }
        order[j] = key;
    }
    std::vector<int> nodeGroup(nNodes, -1);
    for (size_t rank = 0; rank < order.size(); ++rank) {
        int gi = order[rank];
        for (int node : sortedGroups[gi]) nodeGroup[node] = static_cast<int>(rank);
    }

    // Write nodes.csv
    {
        std::ofstream out("nodes.csv");
        out << "node,w1,w2,w3,w4,w5,u,group\n";
        out << std::setprecision(15);
        for (int k = 0; k < nNodes; ++k) {
            out << k << ',';
            for (int j = 0; j < dim; ++j) out << w[k][j] << ',';
            out << uval[k] << ',' << nodeGroup[k] << '\n';
        }
    }
    // Write rows.csv
    {
        std::ofstream out("rows.csv");
        out << "row,node\n";
        for (int i = 0; i < nRows; ++i) out << i << ',' << bestNode[i] << '\n';
    }
    // Write results.json
    {
        std::ofstream out("results.json");
        out << std::setprecision(15);
        out << "{\"qe\": " << qe << ", \"te\": " << te
            << ", \"nodes_used\": " << nodesUsed << ", \"last_cost\": " << lastCost << "}\n";
    }
    return 0;
}
