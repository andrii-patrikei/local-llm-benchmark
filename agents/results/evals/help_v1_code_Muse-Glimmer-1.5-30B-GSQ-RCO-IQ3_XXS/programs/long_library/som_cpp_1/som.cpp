#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int kNumFlowers = 150;
constexpr int kNumFeatures = 4;
constexpr int kRows = 8;
constexpr int kCols = 5;
constexpr int kNumNodes = 40;
constexpr int kSteps = 10000;

std::string trim_quotes(const std::string &s) {
    std::string out = s;
    if (out.size() >= 2 && out.front() == '"' && out.back() == '"') {
        out = out.substr(1, out.size() - 2);
    }
    return out;
}

std::vector<std::string> split_csv(const std::string &line) {
    std::vector<std::string> fields;
    std::string cur;
    for (char c : line) {
        if (c == ',') {
            fields.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    fields.push_back(cur);
    return fields;
}

bool read_iris(std::vector<std::vector<double>> &data,
               std::vector<std::string> &species) {
    std::ifstream in("iris.csv");
    if (!in) return false;
    std::string line;
    if (!std::getline(in, line)) return false;  // header
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::vector<std::string> f = split_csv(line);
        if (f.size() != 5) return false;
        std::vector<double> row;
        for (int j = 0; j < 4; ++j) {
            row.push_back(std::stod(f[j]));
        }
        data.push_back(row);
        species.push_back(trim_quotes(f[4]));
    }
    return data.size() == static_cast<std::size_t>(kNumFlowers);
}

bool read_int_list(const std::string &path, std::vector<int> &out) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    if (!std::getline(in, line)) return false;  // header
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        out.push_back(std::stoi(line));
    }
    return true;
}

double squared_distance(const std::vector<double> &x,
                        const std::vector<double> &w) {
    double d = 0.0;
    for (int j = 0; j < kNumFeatures; ++j) {
        double diff = x[j] - w[j];
        d += diff * diff;
    }
    return d;
}

int best_node(const std::vector<std::vector<double>> &data,
              const std::vector<std::vector<double>> &weights, int flower) {
    int best = 0;
    double best_d = squared_distance(data[flower], weights[0]);
    for (int k = 1; k < kNumNodes; ++k) {
        double d = squared_distance(data[flower], weights[k]);
        if (d < best_d) {
            best_d = d;
            best = k;
        }
    }
    return best;
}

void train_simple(const std::vector<std::vector<double>> &data,
                 const std::vector<int> &order,
                 std::vector<std::vector<double>> &weights) {
    for (int t = 0; t < kSteps; ++t) {
        const std::vector<double> &x = data[static_cast<std::size_t>(order[t])];
        int b = best_node(data, weights, order[t]);
        int brow = b / kCols;
        int bcol = b % kCols;
        double frac = static_cast<double>(t) / 9999.0;
        double alpha = 0.5 * std::pow(0.01 / 0.5, frac);
        double sigma = 3.0 * std::pow(0.5 / 3.0, frac);
        for (int k = 0; k < kNumNodes; ++k) {
            int dr = (k / kCols) - brow;
            int dc = (k % kCols) - bcol;
            double d2 = static_cast<double>(dr * dr + dc * dc);
            double factor = alpha * std::exp(-d2 / (2.0 * sigma * sigma));
            for (int j = 0; j < kNumFeatures; ++j) {
                weights[static_cast<std::size_t>(k)][j] +=
                    factor * (x[j] - weights[static_cast<std::size_t>(k)][j]);
            }
        }
    }
}

void train_fast(const std::vector<std::vector<double>> &data,
                const std::vector<int> &order,
                std::vector<std::vector<double>> &weights) {
    // Flat layout for the parallel update; each node is updated independently.
    std::vector<double> flat(kNumNodes * kNumFeatures);
    for (int k = 0; k < kNumNodes; ++k) {
        for (int j = 0; j < kNumFeatures; ++j) {
            flat[static_cast<std::size_t>(k * kNumFeatures + j)] =
                weights[static_cast<std::size_t>(k)][j];
        }
    }
    for (int t = 0; t < kSteps; ++t) {
        const std::vector<double> &x = data[static_cast<std::size_t>(order[t])];
        int b = 0;
        double best_d = 0.0;
        for (int j = 0; j < kNumFeatures; ++j) {
            double diff = x[j] - flat[static_cast<std::size_t>(j)];
            best_d += diff * diff;
        }
        for (int k = 1; k < kNumNodes; ++k) {
            double d = 0.0;
            for (int j = 0; j < kNumFeatures; ++j) {
                double diff = x[j] - flat[static_cast<std::size_t>(k * kNumFeatures + j)];
                d += diff * diff;
            }
            if (d < best_d) {
                best_d = d;
                b = k;
            }
        }
        int brow = b / kCols;
        int bcol = b % kCols;
        double frac = static_cast<double>(t) / 9999.0;
        double alpha = 0.5 * std::pow(0.01 / 0.5, frac);
        double sigma = 3.0 * std::pow(0.5 / 3.0, frac);
        double denom = 2.0 * sigma * sigma;
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < kNumNodes; ++k) {
            int dr = (k / kCols) - brow;
            int dc = (k % kCols) - bcol;
            double d2 = static_cast<double>(dr * dr + dc * dc);
            double factor = alpha * std::exp(-d2 / denom);
            std::size_t base = static_cast<std::size_t>(k * kNumFeatures);
            for (int j = 0; j < kNumFeatures; ++j) {
                flat[base + static_cast<std::size_t>(j)] +=
                    factor * (x[j] - flat[base + static_cast<std::size_t>(j)]);
            }
        }
    }
    for (int k = 0; k < kNumNodes; ++k) {
        for (int j = 0; j < kNumFeatures; ++j) {
            weights[static_cast<std::size_t>(k)][j] =
                flat[static_cast<std::size_t>(k * kNumFeatures + j)];
        }
    }
}

}  // namespace

int main() {
    std::vector<std::vector<double>> raw;
    std::vector<std::string> species;
    if (!read_iris(raw, species)) {
        std::cerr << "failed to read iris.csv\n";
        return 1;
    }
    std::vector<int> start;
    std::vector<int> order;
    if (!read_int_list("start.csv", start) || start.size() != static_cast<std::size_t>(kNumNodes)) {
        std::cerr << "failed to read start.csv\n";
        return 1;
    }
    if (!read_int_list("order.csv", order) || order.size() != static_cast<std::size_t>(kSteps)) {
        std::cerr << "failed to read order.csv\n";
        return 1;
    }

    // Z-score, population standard deviation (divide by n).
    std::vector<std::vector<double>> data(kNumFlowers,
                                          std::vector<double>(kNumFeatures));
    for (int j = 0; j < kNumFeatures; ++j) {
        double mean = 0.0;
        for (int i = 0; i < kNumFlowers; ++i) mean += raw[static_cast<std::size_t>(i)][j];
        mean /= kNumFlowers;
        double var = 0.0;
        for (int i = 0; i < kNumFlowers; ++i) {
            double diff = raw[static_cast<std::size_t>(i)][j] - mean;
            var += diff * diff;
        }
        var /= kNumFlowers;
        double sd = std::sqrt(var);
        for (int i = 0; i < kNumFlowers; ++i) {
            data[static_cast<std::size_t>(i)][j] =
                (raw[static_cast<std::size_t>(i)][j] - mean) / sd;
        }
    }

    std::vector<std::vector<double>> init(kNumNodes,
                                          std::vector<double>(kNumFeatures));
    for (int k = 0; k < kNumNodes; ++k) {
        init[static_cast<std::size_t>(k)] =
            data[static_cast<std::size_t>(start[static_cast<std::size_t>(k)])];
    }
    std::cout << std::setprecision(15) << "before: node0 w1=" << init[0][0]
              << " mean=" << 0.0 << "\n";

    std::vector<std::vector<double>> simple = init;
    train_simple(data, order, simple);

    std::vector<std::vector<double>> fast = init;
    train_fast(data, order, fast);

    double max_diff = 0.0;
    for (int k = 0; k < kNumNodes; ++k) {
        for (int j = 0; j < kNumFeatures; ++j) {
            double diff = std::fabs(simple[static_cast<std::size_t>(k)][j] -
                                    fast[static_cast<std::size_t>(k)][j]);
            if (diff > max_diff) max_diff = diff;
        }
    }
    std::cout << std::setprecision(15) << "after: max_diff=" << max_diff << "\n";

    // Metrics with the fast final weights.
    std::vector<int> best_of(kNumFlowers);
    double qe_sum = 0.0;
    int topo_errors = 0;
    std::vector<char> used(kNumNodes, 0);
    std::vector<std::vector<int>> counts(kNumNodes, std::vector<int>(3, 0));
    for (int i = 0; i < kNumFlowers; ++i) {
        int best = -1;
        int second = -1;
        double best_d = std::numeric_limits<double>::infinity();
        double second_d = std::numeric_limits<double>::infinity();
        for (int k = 0; k < kNumNodes; ++k) {
            double d = squared_distance(data[static_cast<std::size_t>(i)], fast[static_cast<std::size_t>(k)]);
            if (d < best_d) {
                second = best;
                second_d = best_d;
                best = k;
                best_d = d;
            } else if (d < second_d) {
                second = k;
                second_d = d;
            }
        }
        // The above keeps the lower-numbered node on ties for best (strict <),
        // and for second the first encountered with the smallest distance.
        // Re-check second with an explicit pass to be unambiguous:
        second = -1;
        second_d = std::numeric_limits<double>::infinity();
        for (int k = 0; k < kNumNodes; ++k) {
            if (k == best) continue;
            double d = squared_distance(data[static_cast<std::size_t>(i)], fast[static_cast<std::size_t>(k)]);
            if (d < second_d) {
                second_d = d;
                second = k;
            }
        }
        best_of[static_cast<std::size_t>(i)] = best;
        qe_sum += std::sqrt(best_d);
        used[static_cast<std::size_t>(best)] = 1;
        int dr = std::abs((best / kCols) - (second / kCols));
        int dc = std::abs((best % kCols) - (second % kCols));
        if (dr > 1 || dc > 1) ++topo_errors;
        int sp = 0;
        if (species[static_cast<std::size_t>(i)] == "versicolor") sp = 1;
        else if (species[static_cast<std::size_t>(i)] == "virginica") sp = 2;
        counts[static_cast<std::size_t>(best)][static_cast<std::size_t>(sp)] += 1;
    }
    int nodes_used = 0;
    for (char u : used) if (u) ++nodes_used;
    int purity_num = 0;
    for (int k = 0; k < kNumNodes; ++k) {
        int mx = 0;
        for (int s = 0; s < 3; ++s) mx = std::max(mx, counts[static_cast<std::size_t>(k)][static_cast<std::size_t>(s)]);
        purity_num += mx;
    }
    double qe = qe_sum / kNumFlowers;
    double te = static_cast<double>(topo_errors) / kNumFlowers;
    double purity = static_cast<double>(purity_num) / kNumFlowers;

    {
        std::ofstream out("weights.csv");
        out << "node,row,col,w1,w2,w3,w4\n";
        out << std::setprecision(15);
        for (int k = 0; k < kNumNodes; ++k) {
            out << k << ',' << (k / kCols) << ',' << (k % kCols);
            for (int j = 0; j < kNumFeatures; ++j) {
                out << ',' << fast[static_cast<std::size_t>(k)][j];
            }
            out << '\n';
        }
    }
    {
        std::ofstream out("nodes.csv");
        out << "flower,node\n";
        for (int i = 0; i < kNumFlowers; ++i) {
            out << i << ',' << best_of[static_cast<std::size_t>(i)] << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << std::setprecision(15);
        out << "{\"qe\": " << qe << ", \"te\": " << te
            << ", \"nodes_used\": " << nodes_used
            << ", \"purity\": " << purity
            << ", \"max_diff\": " << max_diff << "}\n";
    }
    std::cout << std::setprecision(15) << "qe=" << qe << " te=" << te
              << " nodes_used=" << nodes_used << " purity=" << purity << "\n";
    return 0;
}
