#include <algorithm>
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
    std::vector<std::string> parts;
    std::string cur;
    bool inQuotes = false;
    for (char c : line) {
        if (c == '"') {
            inQuotes = !inQuotes;
        } else if (c == ',' && !inQuotes) {
            parts.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    parts.push_back(cur);
    return parts;
}

static std::vector<int> readIndexFile(const std::string& path) {
    std::ifstream in(path);
    std::string line;
    std::vector<int> out;
    if (!std::getline(in, line)) return out;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        out.push_back(std::stoi(line));
    }
    return out;
}

static int bestNode(const std::vector<double>& x,
                    const std::vector<std::vector<double>>& w) {
    int best = 0;
    double bestDist = -1.0;
    for (int k = 0; k < 40; ++k) {
        double d = 0.0;
        for (int j = 0; j < 4; ++j) {
            double diff = x[j] - w[k][j];
            d += diff * diff;
        }
        if (bestDist < 0.0 || d < bestDist) {
            bestDist = d;
            best = k;
        }
    }
    return best;
}

static std::vector<std::vector<double>> train(
    const std::vector<std::vector<double>>& data,
    const std::vector<int>& start,
    const std::vector<int>& order,
    bool fast) {
    std::vector<std::vector<double>> w(40, std::vector<double>(4));
    for (int k = 0; k < 40; ++k) {
        for (int j = 0; j < 4; ++j) w[k][j] = data[start[k]][j];
    }

    // Precomputed squared grid distances for the fast version.
    double d2grid[40][40];
    if (fast) {
        for (int k = 0; k < 40; ++k) {
            for (int b = 0; b < 40; ++b) {
                int dr = (k / 5) - (b / 5);
                int dc = (k % 5) - (b % 5);
                d2grid[k][b] = static_cast<double>(dr * dr + dc * dc);
            }
        }
    }

    const double alpha0 = 0.5;
    const double alpha1 = 0.01;
    const double sigma0 = 3.0;
    const double sigma1 = 0.5;

    for (int t = 0; t < 10000; ++t) {
        const std::vector<double>& x = data[order[t]];
        int b = bestNode(x, w);
        double frac = static_cast<double>(t) / 9999.0;
        double alpha = alpha0 * std::pow(alpha1 / alpha0, frac);
        double sigma = sigma0 * std::pow(sigma1 / sigma0, frac);
        double denom = 2.0 * sigma * sigma;

        if (fast) {
            #pragma omp parallel for schedule(static)
            for (int k = 0; k < 40; ++k) {
                double factor = alpha * std::exp(-d2grid[k][b] / denom);
                for (int j = 0; j < 4; ++j) {
                    w[k][j] = w[k][j] + factor * (x[j] - w[k][j]);
                }
            }
        } else {
            int brow = b / 5;
            int bcol = b % 5;
            for (int k = 0; k < 40; ++k) {
                int dr = (k / 5) - brow;
                int dc = (k % 5) - bcol;
                double d2 = static_cast<double>(dr * dr + dc * dc);
                double factor = alpha * std::exp(-d2 / denom);
                for (int j = 0; j < 4; ++j) {
                    w[k][j] = w[k][j] + factor * (x[j] - w[k][j]);
                }
            }
        }
    }
    return w;
}

int main() {
    std::ifstream in("iris.csv");
    if (!in) {
        std::cerr << "cannot open iris.csv\n";
        return 1;
    }
    std::string line;
    if (!std::getline(in, line)) return 1;
    std::vector<Flower> flowers;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto parts = splitCsv(line);
        if (parts.size() < 5) continue;
        Flower f;
        for (int j = 0; j < 4; ++j) f.v[j] = std::stod(parts[j]);
        f.species = parts[4];
        flowers.push_back(f);
    }
    const int n = static_cast<int>(flowers.size());

    double mean[4] = {0.0, 0.0, 0.0, 0.0};
    for (const auto& f : flowers) {
        for (int j = 0; j < 4; ++j) mean[j] += f.v[j];
    }
    for (int j = 0; j < 4; ++j) mean[j] /= static_cast<double>(n);

    double var[4] = {0.0, 0.0, 0.0, 0.0};
    for (const auto& f : flowers) {
        for (int j = 0; j < 4; ++j) {
            double d = f.v[j] - mean[j];
            var[j] += d * d;
        }
    }
    double sd[4];
    for (int j = 0; j < 4; ++j) {
        var[j] /= static_cast<double>(n);
        sd[j] = std::sqrt(var[j]);
    }

    std::vector<std::vector<double>> data(n, std::vector<double>(4));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < 4; ++j) data[i][j] = (flowers[i].v[j] - mean[j]) / sd[j];
    }

    std::vector<int> start = readIndexFile("start.csv");
    std::vector<int> order = readIndexFile("order.csv");

    std::vector<std::vector<double>> wSimple = train(data, start, order, false);
    std::vector<std::vector<double>> wFast = train(data, start, order, true);

    double maxDiff = 0.0;
    for (int k = 0; k < 40; ++k) {
        for (int j = 0; j < 4; ++j) {
            double d = std::fabs(wSimple[k][j] - wFast[k][j]);
            if (d > maxDiff) maxDiff = d;
        }
    }
    const std::vector<std::vector<double>>& w = wSimple;

    std::vector<int> assignment(n);
    double qeSum = 0.0;
    int teCount = 0;
    std::vector<bool> used(40, false);
    for (int i = 0; i < n; ++i) {
        int best = 0;
        double bestDist = -1.0;
        int second = -1;
        double secondDist = -1.0;
        for (int k = 0; k < 40; ++k) {
            double d = 0.0;
            for (int j = 0; j < 4; ++j) {
                double diff = data[i][j] - w[k][j];
                d += diff * diff;
            }
            if (bestDist < 0.0 || d < bestDist) {
                second = best;
                secondDist = bestDist;
                best = k;
                bestDist = d;
            } else if (secondDist < 0.0 || d < secondDist) {
                second = k;
                secondDist = d;
            }
        }
        assignment[i] = best;
        qeSum += std::sqrt(bestDist);
        used[best] = true;
        int dr = std::abs((best / 5) - (second / 5));
        int dc = std::abs((best % 5) - (second % 5));
        if (dr > 1 || dc > 1) ++teCount;
    }
    int nodesUsed = 0;
    for (bool u : used) if (u) ++nodesUsed;

    int correct = 0;
    for (int k = 0; k < 40; ++k) {
        int cSetosa = 0, cVersicolor = 0, cVirginica = 0;
        for (int i = 0; i < n; ++i) {
            if (assignment[i] != k) continue;
            if (flowers[i].species == "setosa") ++cSetosa;
            else if (flowers[i].species == "versicolor") ++cVersicolor;
            else if (flowers[i].species == "virginica") ++cVirginica;
        }
        correct += std::max(std::max(cSetosa, cVersicolor), cVirginica);
    }

    double qe = qeSum / static_cast<double>(n);
    double te = static_cast<double>(teCount) / static_cast<double>(n);
    double purity = static_cast<double>(correct) / static_cast<double>(n);

    {
        std::ofstream out("weights.csv");
        out << "node,row,col,w1,w2,w3,w4\n";
        out << std::setprecision(15);
        for (int k = 0; k < 40; ++k) {
            out << k << ',' << (k / 5) << ',' << (k % 5);
            for (int j = 0; j < 4; ++j) out << ',' << w[k][j];
            out << '\n';
        }
    }
    {
        std::ofstream out("nodes.csv");
        out << "flower,node\n";
        for (int i = 0; i < n; ++i) out << i << ',' << assignment[i] << '\n';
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
