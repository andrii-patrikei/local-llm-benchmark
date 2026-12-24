#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>

struct Flower {
    double v[4];
    std::string species;
};

static std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> out;
    std::string cur;
    bool in_quotes = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (c == '"') {
            in_quotes = !in_quotes;
        } else if (c == ',' && !in_quotes) {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    out.push_back(cur);
    return out;
}

static std::vector<int> read_ints(const std::string& path) {
    std::ifstream in(path);
    std::vector<int> vals;
    std::string line;
    bool first = true;
    while (std::getline(in, line)) {
        if (first) { first = false; continue; }
        if (line.empty()) continue;
        vals.push_back(std::stoi(line));
    }
    return vals;
}

static int best_node(const std::vector<std::vector<double>>& w, const double x[4]) {
    int best = 0;
    double best_d = 0.0;
    for (int k = 0; k < 40; ++k) {
        double d = 0.0;
        for (int j = 0; j < 4; ++j) {
            double diff = x[j] - w[k][j];
            d += diff * diff;
        }
        if (k == 0 || d < best_d) { best = k; best_d = d; }
    }
    return best;
}

static std::vector<std::vector<double>> train_simple(const std::vector<Flower>& data,
                                                    const std::vector<int>& start,
                                                    const std::vector<int>& order) {
    std::vector<std::vector<double>> w(40, std::vector<double>(4));
    for (int k = 0; k < 40; ++k) {
        for (int j = 0; j < 4; ++j) w[k][j] = data[start[k]].v[j];
    }
    for (int t = 0; t < 10000; ++t) {
        const double* x = data[order[t]].v;
        int b = best_node(w, x);
        double frac = (double)t / 9999.0;
        double alpha = 0.5 * std::pow(0.01 / 0.5, frac);
        double sigma = 3.0 * std::pow(0.5 / 3.0, frac);
        int br = b / 5;
        int bc = b % 5;
        for (int k = 0; k < 40; ++k) {
            int dr = (k / 5) - br;
            int dc = (k % 5) - bc;
            double d2 = (double)(dr * dr + dc * dc);
            double neigh = std::exp(-d2 / (2.0 * sigma * sigma));
            for (int j = 0; j < 4; ++j) {
                w[k][j] += alpha * neigh * (x[j] - w[k][j]);
            }
        }
    }
    return w;
}

static std::vector<std::vector<double>> train_fast(const std::vector<Flower>& data,
                                                  const std::vector<int>& start,
                                                  const std::vector<int>& order) {
    std::vector<std::vector<double>> w(40, std::vector<double>(4));
    for (int k = 0; k < 40; ++k) {
        for (int j = 0; j < 4; ++j) w[k][j] = data[start[k]].v[j];
    }
    // Precompute d2[k][b] for all pairs.
    int d2tab[40][40];
    for (int k = 0; k < 40; ++k) {
        for (int b = 0; b < 40; ++b) {
            int dr = (k / 5) - (b / 5);
            int dc = (k % 5) - (b % 5);
            d2tab[k][b] = dr * dr + dc * dc;
        }
    }
    // Precompute alpha and sigma per t.
    std::vector<double> alphas(10000), sigmas(10000);
    for (int t = 0; t < 10000; ++t) {
        double frac = (double)t / 9999.0;
        alphas[t] = 0.5 * std::pow(0.01 / 0.5, frac);
        sigmas[t] = 3.0 * std::pow(0.5 / 3.0, frac);
    }
    for (int t = 0; t < 10000; ++t) {
        const double* x = data[order[t]].v;
        int b = best_node(w, x);
        double alpha = alphas[t];
        double sigma = sigmas[t];
        double denom = 2.0 * sigma * sigma;
        double neigh_factor[40];
        for (int k = 0; k < 40; ++k) {
            neigh_factor[k] = std::exp(-(double)d2tab[k][b] / denom);
        }
        // Node updates are independent: parallelise over k.
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < 40; ++k) {
            double coeff = alpha * neigh_factor[k];
            for (int j = 0; j < 4; ++j) {
                w[k][j] += coeff * (x[j] - w[k][j]);
            }
        }
    }
    return w;
}

int main() {
    std::ifstream in("iris.csv");
    if (!in) { std::cerr << "cannot open iris.csv\n"; return 1; }
    std::string line;
    if (!std::getline(in, line)) return 1; // header
    std::vector<Flower> raw;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto parts = split_csv(line);
        if (parts.size() < 5) continue;
        Flower f;
        for (int j = 0; j < 4; ++j) f.v[j] = std::stod(parts[j]);
        f.species = parts[4];
        raw.push_back(f);
    }
    const int n = (int)raw.size();
    double mean[4] = {0.0, 0.0, 0.0, 0.0};
    for (const auto& f : raw) for (int j = 0; j < 4; ++j) mean[j] += f.v[j];
    for (int j = 0; j < 4; ++j) mean[j] /= (double)n;
    double var[4] = {0.0, 0.0, 0.0, 0.0};
    for (const auto& f : raw) for (int j = 0; j < 4; ++j) {
        double d = f.v[j] - mean[j];
        var[j] += d * d;
    }
    double sd[4];
    for (int j = 0; j < 4; ++j) sd[j] = std::sqrt(var[j] / (double)n);
    std::vector<Flower> data = raw;
    for (auto& f : data) for (int j = 0; j < 4; ++j) f.v[j] = (f.v[j] - mean[j]) / sd[j];

    std::vector<int> start = read_ints("start.csv");
    std::vector<int> order = read_ints("order.csv");
    if (start.size() != 40 || order.size() != 10000) {
        std::cerr << "unexpected start/order sizes\n";
        return 1;
    }

    std::vector<std::vector<double>> w_simple = train_simple(data, start, order);
    std::vector<std::vector<double>> w_fast = train_fast(data, start, order);

    double max_diff = 0.0;
    for (int k = 0; k < 40; ++k) {
        for (int j = 0; j < 4; ++j) {
            double d = std::fabs(w_simple[k][j] - w_fast[k][j]);
            if (d > max_diff) max_diff = d;
        }
    }
    // Use fast version as final weights.
    std::vector<std::vector<double>> w = w_fast;

    // Final assignments and metrics.
    std::vector<int> assign(n);
    std::vector<double> dists(n);
    double qe_sum = 0.0;
    int te_count = 0;
    for (int i = 0; i < n; ++i) {
        double best_d = 0.0, second_d = 0.0;
        int best = -1, second = -1;
        for (int k = 0; k < 40; ++k) {
            double d = 0.0;
            for (int j = 0; j < 4; ++j) {
                double diff = data[i].v[j] - w[k][j];
                d += diff * diff;
            }
            if (best == -1 || d < best_d) {
                // previous best becomes candidate for second
                if (best != -1) { second = best; second_d = best_d; }
                best = k; best_d = d;
            } else if (second == -1 || d < second_d) {
                second = k; second_d = d;
            }
        }
        assign[i] = best;
        dists[i] = std::sqrt(best_d);
        qe_sum += dists[i];
        int dr = std::abs((best / 5) - (second / 5));
        int dc = std::abs((best % 5) - (second % 5));
        if (dr > 1 || dc > 1) te_count++;
    }
    double qe = qe_sum / (double)n;
    double te = (double)te_count / (double)n;

    std::vector<bool> used(40, false);
    for (int a : assign) used[a] = true;
    int nodes_used = 0;
    for (bool u : used) if (u) nodes_used++;

    // Purity: per node most frequent species.
    int correct = 0;
    for (int k = 0; k < 40; ++k) {
        std::vector<std::string> species_list;
        for (int i = 0; i < n; ++i) if (assign[i] == k) species_list.push_back(data[i].species);
        if (species_list.empty()) continue;
        std::sort(species_list.begin(), species_list.end());
        int best_cnt = 0;
        std::size_t idx = 0;
        while (idx < species_list.size()) {
            std::size_t nxt = idx;
            while (nxt < species_list.size() && species_list[nxt] == species_list[idx]) ++nxt;
            int cnt = (int)(nxt - idx);
            if (cnt > best_cnt) best_cnt = cnt;
            idx = nxt;
        }
        correct += best_cnt;
    }
    double purity = (double)correct / (double)n;

    {
        std::ofstream out("weights.csv");
        out << "node,row,col,w1,w2,w3,w4\n";
        out << std::fixed << std::setprecision(15);
        for (int k = 0; k < 40; ++k) {
            out << k << ',' << (k / 5) << ',' << (k % 5);
            for (int j = 0; j < 4; ++j) out << ',' << w[k][j];
            out << '\n';
        }
    }
    {
        std::ofstream out("nodes.csv");
        out << "flower,node\n";
        for (int i = 0; i < n; ++i) out << i << ',' << assign[i] << '\n';
    }
    {
        std::ofstream out("results.json");
        out << std::fixed << std::setprecision(15);
        out << "{\"qe\": " << qe << ", \"te\": " << te
            << ", \"nodes_used\": " << nodes_used << ", \"purity\": " << purity
            << ", \"max_diff\": " << max_diff << "}\n";
    }
    return 0;
}
