#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

struct Flower {
    double x[4];
    std::string species;
};

std::string trim_quotes(const std::string &s) {
    std::string out = s;
    if (out.size() >= 2 && out.front() == '"' && out.back() == '"') {
        out = out.substr(1, out.size() - 2);
    }
    return out;
}

std::vector<std::string> split_csv(const std::string &line) {
    std::vector<std::string> parts;
    std::string cur;
    std::istringstream ss(line);
    while (std::getline(ss, cur, ',')) {
        parts.push_back(cur);
    }
    return parts;
}

bool read_iris(const std::string &path, std::vector<Flower> &flowers) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    if (!std::getline(in, line)) return false; // header
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::vector<std::string> p = split_csv(line);
        if (p.size() != 5) return false;
        Flower f;
        for (int j = 0; j < 4; ++j) f.x[j] = std::stod(p[j]);
        f.species = trim_quotes(p[4]);
        flowers.push_back(f);
    }
    return true;
}

bool read_index_file(const std::string &path, std::vector<int> &vals) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    if (!std::getline(in, line)) return false; // header
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        vals.push_back(std::stoi(line));
    }
    return true;
}

double sq_dist(const double *a, const double *b) {
    double s = 0.0;
    for (int j = 0; j < 4; ++j) {
        double d = a[j] - b[j];
        s += d * d;
    }
    return s;
}

std::vector<double> train_simple(const std::vector<double> &data,
                                  const std::vector<int> &start,
                                  const std::vector<int> &order) {
    const int rows = 8;
    const int cols = 5;
    const int n_nodes = 40;
    std::vector<double> w(n_nodes * 4);
    for (int k = 0; k < n_nodes; ++k) {
        int idx = start[k];
        for (int j = 0; j < 4; ++j) w[k * 4 + j] = data[idx * 4 + j];
    }
    const int T = static_cast<int>(order.size());
    for (int t = 0; t < T; ++t) {
        const double *x = &data[order[t] * 4];
        int best = 0;
        double best_dist = sq_dist(x, &w[0]);
        for (int k = 1; k < n_nodes; ++k) {
            double d = sq_dist(x, &w[k * 4]);
            if (d < best_dist) {
                best_dist = d;
                best = k;
            }
        }
        double frac = static_cast<double>(t) / 9999.0;
        double alpha = 0.5 * std::pow(0.01 / 0.5, frac);
        double sigma = 3.0 * std::pow(0.5 / 3.0, frac);
        int br = best / cols;
        int bc = best % cols;
        for (int k = 0; k < n_nodes; ++k) {
            int kr = k / cols;
            int kc = k % cols;
            int dr = kr - br;
            int dc = kc - bc;
            double d2 = static_cast<double>(dr * dr + dc * dc);
            double factor = alpha * std::exp(-d2 / (2.0 * sigma * sigma));
            for (int j = 0; j < 4; ++j) {
                w[k * 4 + j] += factor * (x[j] - w[k * 4 + j]);
            }
        }
        (void)rows;
    }
    return w;
}

std::vector<double> train_fast(const std::vector<double> &data,
                               const std::vector<int> &start,
                               const std::vector<int> &order) {
    const int rows = 8;
    const int cols = 5;
    const int n_nodes = 40;
    std::vector<double> w(n_nodes * 4);
    for (int k = 0; k < n_nodes; ++k) {
        int idx = start[k];
        for (int j = 0; j < 4; ++j) w[k * 4 + j] = data[idx * 4 + j];
    }
    // Precomputed grid coordinates and squared grid distances d2[k][b].
    int node_row[40];
    int node_col[40];
    double d2_table[40][40];
    for (int k = 0; k < n_nodes; ++k) {
        node_row[k] = k / cols;
        node_col[k] = k % cols;
    }
    for (int k = 0; k < n_nodes; ++k) {
        for (int b = 0; b < n_nodes; ++b) {
            int dr = node_row[k] - node_row[b];
            int dc = node_col[k] - node_col[b];
            d2_table[k][b] = static_cast<double>(dr * dr + dc * dc);
        }
    }
    const int T = static_cast<int>(order.size());
    for (int t = 0; t < T; ++t) {
        const double *x = &data[order[t] * 4];
        int best = 0;
        double best_dist = std::numeric_limits<double>::infinity();
        // Parallel BMU search; critical section only on improvement,
        // preserving the lowest-number tie rule.
        #pragma omp parallel
        {
            int local_best = -1;
            double local_dist = std::numeric_limits<double>::infinity();
            #pragma omp for
            for (int k = 0; k < n_nodes; ++k) {
                double d = sq_dist(x, &w[k * 4]);
                if (d < local_dist || (d == local_dist && (local_best == -1 || k < local_best))) {
                    local_dist = d;
                    local_best = k;
                }
            }
            #pragma omp critical
            {
                if (local_best != -1 &&
                    (local_dist < best_dist ||
                     (local_dist == best_dist && local_best < best))) {
                    best_dist = local_dist;
                    best = local_best;
                }
            }
        }
        double frac = static_cast<double>(t) / 9999.0;
        double alpha = 0.5 * std::pow(0.01 / 0.5, frac);
        double sigma = 3.0 * std::pow(0.5 / 3.0, frac);
        double denom = 2.0 * sigma * sigma;
        // Parallel neighbourhood update: nodes are independent.
        #pragma omp parallel for
        for (int k = 0; k < n_nodes; ++k) {
            double factor = alpha * std::exp(-d2_table[k][best] / denom);
            for (int j = 0; j < 4; ++j) {
                w[k * 4 + j] += factor * (x[j] - w[k * 4 + j]);
            }
        }
        (void)rows;
    }
    return w;
}

int main() {
    std::vector<Flower> flowers;
    if (!read_iris("iris.csv", flowers)) {
        std::cerr << "Failed to read iris.csv\n";
        return 1;
    }
    std::vector<int> start;
    std::vector<int> order;
    if (!read_index_file("start.csv", start) || start.size() != 40) {
        std::cerr << "Failed to read start.csv\n";
        return 1;
    }
    if (!read_index_file("order.csv", order) || order.size() != 10000) {
        std::cerr << "Failed to read order.csv\n";
        return 1;
    }
    const int n = static_cast<int>(flowers.size());
    // Z-score with population standard deviation (divide by n).
    double mean[4] = {0.0, 0.0, 0.0, 0.0};
    for (const auto &f : flowers) {
        for (int j = 0; j < 4; ++j) mean[j] += f.x[j];
    }
    for (int j = 0; j < 4; ++j) mean[j] /= static_cast<double>(n);
    double sd[4] = {0.0, 0.0, 0.0, 0.0};
    for (const auto &f : flowers) {
        for (int j = 0; j < 4; ++j) {
            double d = f.x[j] - mean[j];
            sd[j] += d * d;
        }
    }
    for (int j = 0; j < 4; ++j) sd[j] = std::sqrt(sd[j] / static_cast<double>(n));

    std::vector<double> data(n * 4);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < 4; ++j) {
            data[i * 4 + j] = (flowers[i].x[j] - mean[j]) / sd[j];
        }
    }

    std::vector<double> w_simple = train_simple(data, start, order);
    std::vector<double> w_fast = train_fast(data, start, order);

    double max_diff = 0.0;
    for (std::size_t i = 0; i < w_simple.size(); ++i) {
        double d = std::fabs(w_simple[i] - w_fast[i]);
        if (d > max_diff) max_diff = d;
    }
    const std::vector<double> &w = w_fast;

    // Metrics with final (fast) weights.
    std::vector<int> best_node(n, 0);
    std::vector<int> second_node(n, 0);
    std::vector<double> best_dist(n, 0.0);
    double qe_sum = 0.0;
    int te_count = 0;
    std::vector<char> used(40, 0);
    for (int i = 0; i < n; ++i) {
        const double *x = &data[i * 4];
        std::vector<std::pair<double, int>> dists;
        dists.reserve(40);
        for (int k = 0; k < 40; ++k) dists.emplace_back(sq_dist(x, &w[k * 4]), k);
        std::sort(dists.begin(), dists.end(),
                  [](const std::pair<double, int> &a, const std::pair<double, int> &b) {
                      if (a.first != b.first) return a.first < b.first;
                      return a.second < b.second;
                  });
        best_node[i] = dists[0].second;
        second_node[i] = dists[1].second;
        best_dist[i] = dists[0].first;
        qe_sum += std::sqrt(best_dist[i]);
        used[best_node[i]] = 1;
        int br = best_node[i] / 5;
        int bc = best_node[i] % 5;
        int sr = second_node[i] / 5;
        int sc = second_node[i] % 5;
        if (!(std::abs(br - sr) <= 1 && std::abs(bc - sc) <= 1)) {
            ++te_count;
        }
    }
    double qe = qe_sum / static_cast<double>(n);
    double te = static_cast<double>(te_count) / static_cast<double>(n);
    int nodes_used = 0;
    for (char u : used) if (u) ++nodes_used;
    // Purity: per node, count of the most frequent species (ties: one counts).
    // Species are compared by string; collect distinct species per node.
    long long purity_count = 0;
    for (int k = 0; k < 40; ++k) {
        std::vector<std::string> species_list;
        std::vector<int> counts;
        for (int i = 0; i < n; ++i) {
            if (best_node[i] != k) continue;
            auto it = std::find(species_list.begin(), species_list.end(), flowers[i].species);
            if (it == species_list.end()) {
                species_list.push_back(flowers[i].species);
                counts.push_back(1);
            } else {
                counts[static_cast<std::size_t>(std::distance(species_list.begin(), it))] += 1;
            }
        }
        int mx = 0;
        for (int c : counts) if (c > mx) mx = c;
        purity_count += mx;
    }
    double purity = static_cast<double>(purity_count) / static_cast<double>(n);

    {
        std::ofstream out("weights.csv");
        out << "node,row,col,w1,w2,w3,w4\n";
        out << std::setprecision(17);
        for (int k = 0; k < 40; ++k) {
            out << k << ',' << (k / 5) << ',' << (k % 5)
                << ',' << w[k * 4 + 0] << ',' << w[k * 4 + 1]
                << ',' << w[k * 4 + 2] << ',' << w[k * 4 + 3] << '\n';
        }
    }
    {
        std::ofstream out("nodes.csv");
        out << "flower,node\n";
        for (int i = 0; i < n; ++i) out << i << ',' << best_node[i] << '\n';
    }
    {
        std::ofstream out("results.json");
        out << std::setprecision(17);
        out << "{\"qe\": " << qe << ", \"te\": " << te
            << ", \"nodes_used\": " << nodes_used
            << ", \"purity\": " << purity
            << ", \"max_diff\": " << max_diff << "}\n";
    }
    return 0;
}
