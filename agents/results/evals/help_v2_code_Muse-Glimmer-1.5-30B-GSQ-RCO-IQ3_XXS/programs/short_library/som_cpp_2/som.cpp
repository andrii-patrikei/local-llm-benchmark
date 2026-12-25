#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <omp.h>
#include <vector>

namespace {

std::string trim(const std::string &s) {
    std::size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    std::size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

std::vector<std::string> split_csv(const std::string &line) {
    std::vector<std::string> parts;
    std::string cur;
    for (char c : line) {
        if (c == ',') {
            parts.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    parts.push_back(cur);
    for (auto &p : parts) {
        p = trim(p);
        if (p.size() >= 2 && p.front() == '"' && p.back() == '"') {
            p = p.substr(1, p.size() - 2);
        }
    }
    return parts;
}

std::vector<int> read_index_file(const std::string &path) {
    std::ifstream in(path);
    if (!in) {
        std::cerr << "cannot open " << path << "\n";
        return {};
    }
    std::string line;
    std::vector<int> out;
    bool first = true;
    while (std::getline(in, line)) {
        if (first) {
            first = false;
            continue;
        }
        if (trim(line).empty()) continue;
        out.push_back(std::stoi(trim(line)));
    }
    return out;
}

int best_node(const std::vector<double> &x, const std::vector<double> &w) {
    int best = 0;
    double best_d = 0.0;
    for (int k = 0; k < 40; ++k) {
        double d = 0.0;
        for (int j = 0; j < 4; ++j) {
            double diff = x[j] - w[static_cast<std::size_t>(k) * 4 + j];
            d += diff * diff;
        }
        if (k == 0 || d < best_d) {
            best = k;
            best_d = d;
        }
    }
    return best;
}

std::vector<double> train_simple(const std::vector<std::vector<double>> &data,
                                const std::vector<int> &start,
                                const std::vector<int> &order) {
    std::vector<double> w(40 * 4);
    for (int k = 0; k < 40; ++k) {
        for (int j = 0; j < 4; ++j) {
            w[static_cast<std::size_t>(k) * 4 + j] = data[static_cast<std::size_t>(start[k])][j];
        }
    }
    for (int t = 0; t < 10000; ++t) {
        const std::vector<double> &x = data[static_cast<std::size_t>(order[static_cast<std::size_t>(t)])];
        int b = best_node(x, w);
        int brow = b / 5;
        int bcol = b % 5;
        double frac = static_cast<double>(t) / 9999.0;
        double alpha = 0.5 * std::pow(0.01 / 0.5, frac);
        double sigma = 3.0 * std::pow(0.5 / 3.0, frac);
        for (int k = 0; k < 40; ++k) {
            int dr = k / 5 - brow;
            int dc = k % 5 - bcol;
            double d2 = static_cast<double>(dr * dr + dc * dc);
            double infl = alpha * std::exp(-d2 / (2.0 * sigma * sigma));
            for (int j = 0; j < 4; ++j) {
                std::size_t idx = static_cast<std::size_t>(k) * 4 + j;
                w[idx] = w[idx] + infl * (x[j] - w[idx]);
            }
        }
    }
    return w;
}

std::vector<double> train_fast(const std::vector<std::vector<double>> &data,
                               const std::vector<int> &start,
                               const std::vector<int> &order) {
    // Precomputed geometry and squared grid distances.
    int rows_arr[40];
    int cols_arr[40];
    double d2_table[40][40];
    for (int k = 0; k < 40; ++k) {
        rows_arr[k] = k / 5;
        cols_arr[k] = k % 5;
    }
    for (int k = 0; k < 40; ++k) {
        for (int b = 0; b < 40; ++b) {
            int dr = rows_arr[k] - rows_arr[b];
            int dc = cols_arr[k] - cols_arr[b];
            d2_table[k][b] = static_cast<double>(dr * dr + dc * dc);
        }
    }
    std::vector<double> w(40 * 4);
    for (int k = 0; k < 40; ++k) {
        for (int j = 0; j < 4; ++j) {
            w[static_cast<std::size_t>(k) * 4 + j] = data[static_cast<std::size_t>(start[k])][j];
        }
    }
    double influence[40];
    for (int t = 0; t < 10000; ++t) {
        const std::vector<double> &x = data[static_cast<std::size_t>(order[static_cast<std::size_t>(t)])];
        // Parallel best-node search: each thread finds its local best, then combine.
        int local_best[40];
        double local_dist[40];
        int nthreads_used = 1;
#pragma omp parallel
        {
#pragma omp single
            nthreads_used = omp_get_num_threads();
            int tid = omp_get_thread_num();
            int nthreads = omp_get_num_threads();
            int lo = tid * 40 / nthreads;
            int hi = (tid + 1) * 40 / nthreads;
            int lb = lo;
            double ld = 0.0;
            for (int k = lo; k < hi; ++k) {
                double d = 0.0;
                for (int j = 0; j < 4; ++j) {
                    double diff = x[j] - w[static_cast<std::size_t>(k) * 4 + j];
                    d += diff * diff;
                }
                if (k == lo || d < ld) {
                    lb = k;
                    ld = d;
                }
            }
            local_best[tid] = lb;
            local_dist[tid] = ld;
        }
        int b = local_best[0];
        double best_d = local_dist[0];
        for (int i = 1; i < nthreads_used; ++i) {
            if (local_dist[i] < best_d || (local_dist[i] == best_d && local_best[i] < b)) {
                b = local_best[i];
                best_d = local_dist[i];
            }
        }
        double frac = static_cast<double>(t) / 9999.0;
        double alpha = 0.5 * std::pow(0.01 / 0.5, frac);
        double sigma = 3.0 * std::pow(0.5 / 3.0, frac);
        double denom = 2.0 * sigma * sigma;
#pragma omp parallel for schedule(static)
        for (int k = 0; k < 40; ++k) {
            influence[k] = alpha * std::exp(-d2_table[k][b] / denom);
        }
#pragma omp parallel for schedule(static)
        for (int k = 0; k < 40; ++k) {
            double infl = influence[k];
            std::size_t base = static_cast<std::size_t>(k) * 4;
            for (int j = 0; j < 4; ++j) {
                w[base + static_cast<std::size_t>(j)] =
                    w[base + static_cast<std::size_t>(j)] + infl * (x[j] - w[base + static_cast<std::size_t>(j)]);
            }
        }
    }
    return w;
}

}  // namespace

int main() {
    std::ifstream in("iris.csv");
    if (!in) {
        std::cerr << "cannot open iris.csv\n";
        return 1;
    }
    std::string line;
    std::vector<std::vector<double>> raw;
    std::vector<std::string> species;
    bool first = true;
    while (std::getline(in, line)) {
        if (first) {
            first = false;
            continue;
        }
        if (trim(line).empty()) continue;
        auto parts = split_csv(line);
        if (parts.size() != 5) continue;
        std::vector<double> row;
        for (int j = 0; j < 4; ++j) row.push_back(std::stod(parts[static_cast<std::size_t>(j)]));
        raw.push_back(row);
        species.push_back(parts[4]);
    }
    const int n = static_cast<int>(raw.size());
    std::vector<double> mean(4, 0.0);
    for (auto &r : raw) {
        for (int j = 0; j < 4; ++j) mean[static_cast<std::size_t>(j)] += r[static_cast<std::size_t>(j)];
    }
    for (int j = 0; j < 4; ++j) mean[static_cast<std::size_t>(j)] /= n;
    std::vector<double> sd(4, 0.0);
    for (auto &r : raw) {
        for (int j = 0; j < 4; ++j) {
            double diff = r[static_cast<std::size_t>(j)] - mean[static_cast<std::size_t>(j)];
            sd[static_cast<std::size_t>(j)] += diff * diff;
        }
    }
    for (int j = 0; j < 4; ++j) sd[static_cast<std::size_t>(j)] = std::sqrt(sd[static_cast<std::size_t>(j)] / n);

    std::vector<std::vector<double>> data(static_cast<std::size_t>(n), std::vector<double>(4));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < 4; ++j) {
            data[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                (raw[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] - mean[static_cast<std::size_t>(j)]) /
                sd[static_cast<std::size_t>(j)];
        }
    }

    std::vector<int> start = read_index_file("start.csv");
    std::vector<int> order = read_index_file("order.csv");

    std::vector<double> w_simple = train_simple(data, start, order);
    std::vector<double> w_fast = train_fast(data, start, order);

    double max_diff = 0.0;
    for (std::size_t i = 0; i < w_simple.size(); ++i) {
        double d = std::fabs(w_simple[i] - w_fast[i]);
        if (d > max_diff) max_diff = d;
    }

    // Use the simple version's final weights as canonical (they agree with fast).
    const std::vector<double> &w = w_simple;

    std::vector<int> best(n, 0);
    std::vector<int> second(n, -1);
    double qe_sum = 0.0;
    int te_count = 0;
    std::vector<int> used(40, 0);
    for (int i = 0; i < n; ++i) {
        double d1 = 0.0, d2 = 0.0;
        int b1 = -1, b2 = -1;
        for (int k = 0; k < 40; ++k) {
            double d = 0.0;
            for (int j = 0; j < 4; ++j) {
                double diff = data[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] -
                             w[static_cast<std::size_t>(k) * 4 + static_cast<std::size_t>(j)];
                d += diff * diff;
            }
            if (b1 == -1 || d < d1) {
                b2 = b1;
                d2 = d1;
                b1 = k;
                d1 = d;
            } else if (b2 == -1 || d < d2) {
                b2 = k;
                d2 = d;
            }
        }
        best[static_cast<std::size_t>(i)] = b1;
        second[static_cast<std::size_t>(i)] = b2;
        qe_sum += std::sqrt(d1);
        used[static_cast<std::size_t>(b1)] = 1;
        int dr = std::abs(b1 / 5 - b2 / 5);
        int dc = std::abs(b1 % 5 - b2 % 5);
        if (dr > 1 || dc > 1) ++te_count;
    }
    double qe = qe_sum / n;
    double te = static_cast<double>(te_count) / n;

    // Purity: majority species per node, tie-break by first in sorted order
    // (setosa, versicolor, virginica) -- i.e. strict > when scanning that order.
    std::vector<std::string> order_species = {"setosa", "versicolor", "virginica"};
    std::vector<std::string> majority(40);
    int purity_count = 0;
    for (int k = 0; k < 40; ++k) {
        std::vector<int> counts(3, 0);
        for (int i = 0; i < n; ++i) {
            if (best[static_cast<std::size_t>(i)] != k) continue;
            for (std::size_t s = 0; s < order_species.size(); ++s) {
                if (species[static_cast<std::size_t>(i)] == order_species[s]) {
                    counts[s]++;
                    break;
                }
            }
        }
        int best_s = 0;
        for (std::size_t s = 1; s < order_species.size(); ++s) {
            if (counts[s] > counts[static_cast<std::size_t>(best_s)]) best_s = static_cast<int>(s);
        }
        majority[static_cast<std::size_t>(k)] = order_species[static_cast<std::size_t>(best_s)];
    }
    for (int i = 0; i < n; ++i) {
        if (species[static_cast<std::size_t>(i)] == majority[static_cast<std::size_t>(best[static_cast<std::size_t>(i)])]) {
            ++purity_count;
        }
    }
    double purity = static_cast<double>(purity_count) / n;
    int nodes_used = 0;
    for (int u : used) if (u) ++nodes_used;

    {
        std::ofstream out("weights.csv");
        out << "node,row,col,w1,w2,w3,w4\n";
        out << std::setprecision(15);
        for (int k = 0; k < 40; ++k) {
            out << k << ',' << (k / 5) << ',' << (k % 5);
            for (int j = 0; j < 4; ++j) {
                out << ',' << w[static_cast<std::size_t>(k) * 4 + static_cast<std::size_t>(j)];
            }
            out << '\n';
        }
    }
    {
        std::ofstream out("nodes.csv");
        out << "flower,node\n";
        for (int i = 0; i < n; ++i) {
            out << i << ',' << best[static_cast<std::size_t>(i)] << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << std::setprecision(15);
        out << "{\"qe\": " << qe << ", \"te\": " << te << ", \"nodes_used\": " << nodes_used
            << ", \"purity\": " << purity << ", \"max_diff\": " << max_diff << "}\n";
    }
    return 0;
}
