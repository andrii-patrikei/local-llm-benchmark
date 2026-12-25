#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

std::string trim(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c != '"' && c != '\r' && c != ' ') {
            out.push_back(c);
        }
    }
    return out;
}

std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    for (char c : line) {
        if (c == ',') {
            fields.push_back(trim(cur));
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    fields.push_back(trim(cur));
    return fields;
}

std::vector<std::string> read_lines(const std::string& path) {
    std::ifstream in(path);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty()) {
            lines.push_back(line);
        }
    }
    return lines;
}

int find_bmu(const std::vector<double>& data, const std::vector<double>& weights, int best_node) {
    double best_dist = std::numeric_limits<double>::infinity();
    int best = 0;
    for (int k = 0; k < 40; ++k) {
        double d = 0.0;
        for (int j = 0; j < 4; ++j) {
            double diff = data[static_cast<std::size_t>(best_node) * 4 + j] - weights[static_cast<std::size_t>(k) * 4 + j];
            d += diff * diff;
        }
        if (d < best_dist) {
            best_dist = d;
            best = k;
        }
    }
    return best;
}

std::vector<double> train_simple(const std::vector<double>& data, const std::vector<int>& start,
                                const std::vector<int>& order) {
    std::vector<double> w(40 * 4);
    for (int k = 0; k < 40; ++k) {
        for (int j = 0; j < 4; ++j) {
            w[static_cast<std::size_t>(k) * 4 + j] = data[static_cast<std::size_t>(start[k]) * 4 + j];
        }
    }
    for (int t = 0; t < 10000; ++t) {
        int flower = order[t];
        int b = find_bmu(data, w, flower);
        double frac = static_cast<double>(t) / 9999.0;
        double alpha = 0.5 * std::pow(0.01 / 0.5, frac);
        double sigma = 3.0 * std::pow(0.5 / 3.0, frac);
        double denom = 2.0 * sigma * sigma;
        for (int k = 0; k < 40; ++k) {
            int dr = (k / 5) - (b / 5);
            int dc = (k % 5) - (b % 5);
            double d2 = static_cast<double>(dr * dr + dc * dc);
            double factor = alpha * std::exp(-d2 / denom);
            for (int j = 0; j < 4; ++j) {
                std::size_t idx = static_cast<std::size_t>(k) * 4 + j;
                w[idx] = w[idx] + factor * (data[static_cast<std::size_t>(flower) * 4 + j] - w[idx]);
            }
        }
    }
    return w;
}

std::vector<double> train_fast(const std::vector<double>& data, const std::vector<int>& start,
                              const std::vector<int>& order) {
    std::vector<double> w(40 * 4);
    for (int k = 0; k < 40; ++k) {
        for (int j = 0; j < 4; ++j) {
            w[static_cast<std::size_t>(k) * 4 + j] = data[static_cast<std::size_t>(start[k]) * 4 + j];
        }
    }
    // Precompute decay schedules and the 40x40 squared grid distances.
    std::vector<double> alphas(10000);
    std::vector<double> sigmas(10000);
    for (int t = 0; t < 10000; ++t) {
        double frac = static_cast<double>(t) / 9999.0;
        alphas[t] = 0.5 * std::pow(0.01 / 0.5, frac);
        sigmas[t] = 3.0 * std::pow(0.5 / 3.0, frac);
    }
    double d2_table[40][40];
    for (int k = 0; k < 40; ++k) {
        for (int b = 0; b < 40; ++b) {
            int dr = (k / 5) - (b / 5);
            int dc = (k % 5) - (b % 5);
            d2_table[k][b] = static_cast<double>(dr * dr + dc * dc);
        }
    }
    const double* w_ptr = w.data();
    const double* data_ptr = data.data();
    for (int t = 0; t < 10000; ++t) {
        int flower = order[t];
        int b = find_bmu(data, w, flower);
        double denom = 2.0 * sigmas[t] * sigmas[t];
        // Each node update reads only its own weights and the input, so
        // nodes can be updated in parallel without changing the arithmetic.
#pragma omp parallel for
        for (int k = 0; k < 40; ++k) {
            double factor = alphas[t] * std::exp(-d2_table[k][b] / denom);
            std::size_t base = static_cast<std::size_t>(k) * 4;
            std::size_t fbase = static_cast<std::size_t>(flower) * 4;
            for (int j = 0; j < 4; ++j) {
                w[base + j] = w_ptr[base + j] + factor * (data_ptr[fbase + j] - w_ptr[base + j]);
            }
        }
    }
    return w;
}

} // namespace

int main() {
    std::vector<std::string> iris_lines = read_lines("iris.csv");
    std::vector<std::vector<double>> raw(150, std::vector<double>(4));
    std::vector<std::string> species(150);
    for (std::size_t i = 1; i < iris_lines.size(); ++i) {
        std::vector<std::string> f = split_csv(iris_lines[i]);
        for (int j = 0; j < 4; ++j) {
            raw[i - 1][j] = std::stod(f[j]);
        }
        species[i - 1] = f[4];
    }
    std::vector<double> mean(4, 0.0);
    for (int i = 0; i < 150; ++i) {
        for (int j = 0; j < 4; ++j) {
            mean[j] += raw[i][j];
        }
    }
    for (int j = 0; j < 4; ++j) {
        mean[j] /= 150.0;
    }
    std::vector<double> sd(4, 0.0);
    for (int i = 0; i < 150; ++i) {
        for (int j = 0; j < 4; ++j) {
            double diff = raw[i][j] - mean[j];
            sd[j] += diff * diff;
        }
    }
    for (int j = 0; j < 4; ++j) {
        sd[j] = std::sqrt(sd[j] / 150.0);
    }
    std::vector<double> data(150 * 4);
    for (int i = 0; i < 150; ++i) {
        for (int j = 0; j < 4; ++j) {
            data[static_cast<std::size_t>(i) * 4 + j] = (raw[i][j] - mean[j]) / sd[j];
        }
    }

    std::vector<int> start;
    std::vector<std::string> start_lines = read_lines("start.csv");
    for (std::size_t i = 1; i < start_lines.size(); ++i) {
        start.push_back(std::stoi(split_csv(start_lines[i])[0]));
    }
    std::vector<int> order;
    std::vector<std::string> order_lines = read_lines("order.csv");
    for (std::size_t i = 1; i < order_lines.size(); ++i) {
        order.push_back(std::stoi(split_csv(order_lines[i])[0]));
    }

    std::vector<double> w_simple = train_simple(data, start, order);
    std::vector<double> w_fast = train_fast(data, start, order);

    double max_diff = 0.0;
    for (std::size_t i = 0; i < w_simple.size(); ++i) {
        double diff = std::fabs(w_simple[i] - w_fast[i]);
        if (diff > max_diff) {
            max_diff = diff;
        }
    }
    const std::vector<double>& w = w_fast;

    std::vector<int> best_node(150);
    std::vector<int> second_node(150);
    double qe_sum = 0.0;
    int te_count = 0;
    std::vector<bool> used(40, false);
    for (int i = 0; i < 150; ++i) {
        double best_dist = std::numeric_limits<double>::infinity();
        double second_dist = std::numeric_limits<double>::infinity();
        int best = 0;
        int second = -1;
        for (int k = 0; k < 40; ++k) {
            double d = 0.0;
            for (int j = 0; j < 4; ++j) {
                double diff = data[static_cast<std::size_t>(i) * 4 + j] - w[static_cast<std::size_t>(k) * 4 + j];
                d += diff * diff;
            }
            if (d < best_dist) {
                second_dist = best_dist;
                second = best;
                best_dist = d;
                best = k;
            } else if (d < second_dist) {
                second_dist = d;
                second = k;
            }
        }
        best_node[i] = best;
        second_node[i] = second;
        qe_sum += std::sqrt(best_dist);
        used[static_cast<std::size_t>(best)] = true;
        int dr = std::abs((best / 5) - (second / 5));
        int dc = std::abs((best % 5) - (second % 5));
        if (dr > 1 || dc > 1) {
            ++te_count;
        }
    }
    double qe = qe_sum / 150.0;
    double te = static_cast<double>(te_count) / 150.0;
    int nodes_used = 0;
    for (bool u : used) {
        if (u) {
            ++nodes_used;
        }
    }
    // Purity: for each node pick one most-frequent species (ties broken
    // by the order species first appear in the file, i.e. setosa,
    // versicolor, virginica); only that one species counts.
    std::vector<std::string> species_order;
    for (const std::string& s : species) {
        if (std::find(species_order.begin(), species_order.end(), s) == species_order.end()) {
            species_order.push_back(s);
        }
    }
    int purity_count = 0;
    for (int k = 0; k < 40; ++k) {
        int best_count = -1;
        std::string best_species;
        for (const std::string& s : species_order) {
            int cnt = 0;
            for (int i = 0; i < 150; ++i) {
                if (best_node[i] == k && species[i] == s) {
                    ++cnt;
                }
            }
            if (cnt > best_count) {
                best_count = cnt;
                best_species = s;
            }
        }
        if (best_count > 0) {
            purity_count += best_count;
        }
        (void)best_species;
    }
    double purity = static_cast<double>(purity_count) / 150.0;

    {
        std::ofstream out("weights.csv");
        out << "node,row,col,w1,w2,w3,w4\n";
        out << std::setprecision(17);
        for (int k = 0; k < 40; ++k) {
            out << k << ',' << (k / 5) << ',' << (k % 5);
            for (int j = 0; j < 4; ++j) {
                out << ',' << w[static_cast<std::size_t>(k) * 4 + j];
            }
            out << '\n';
        }
    }
    {
        std::ofstream out("nodes.csv");
        out << "flower,node\n";
        for (int i = 0; i < 150; ++i) {
            out << i << ',' << best_node[i] << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << std::setprecision(17);
        out << "{\"qe\": " << qe << ", \"te\": " << te << ", \"nodes_used\": " << nodes_used
            << ", \"purity\": " << purity << ", \"max_diff\": " << max_diff << "}\n";
    }
    return 0;
}
