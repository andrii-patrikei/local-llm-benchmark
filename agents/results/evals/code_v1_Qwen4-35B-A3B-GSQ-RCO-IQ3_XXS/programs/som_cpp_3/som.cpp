// Self-organizing map (Kohonen) on the iris data.
//   - Z-scores the 4 measurements (population sd, divisor n = 150).
//   - 8 x 5 grid of 40 nodes, initial weights = z-scored start flowers.
//   - 10000 steps, one flower per step, exponential alpha and sigma decay.
//   - The training is done twice: once with plain loops ("simple"),
//     once with an OpenMP parallel version ("fast").  The final weights of
//     both runs are compared (max_diff), which proves the fast version is right.
//
// Build:  g++ -O2 -std=c++17 -Wall -Wextra -fopenmp som.cpp -o som
// Run:    ./som

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <omp.h>

namespace {

const int ROWS = 8;
const int COLS = 5;
const int NODES = ROWS * COLS;   // 40
const int DIM = 4;

struct Flower {
    double x[DIM];
    int species;
};

std::vector<std::string> split(const std::string& line, char sep) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : line) {
        if (c == sep) {
            out.push_back(cur);
            cur.clear();
        } else {
            cur += c;
        }
    }
    out.push_back(cur);
    return out;
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

// Reads iris.csv -> measurements, species index, species names.
std::vector<Flower> read_iris(const std::string& path) {
    std::ifstream in(path.c_str());
    if (!in) {
        std::cerr << "cannot open " << path << "\n";
        std::exit(1);
    }
    std::vector<Flower> flowers;
    std::vector<std::string> names;
    std::string line;
    std::getline(in, line);  // header
    while (std::getline(in, line)) {
        if (trim(line).empty()) continue;
        std::vector<std::string> f = split(line, ',');
        if (f.size() < 5) {
            std::cerr << "bad line: " << line << "\n";
            std::exit(1);
        }
        Flower fl;
        for (int j = 0; j < DIM; ++j) fl.x[j] = std::atof(f[j].c_str());
        std::string sp = trim(f[DIM]);
        while (sp.size() > 1 && (sp.front() == '"' || sp.front() == '\'')) sp.erase(sp.begin());
        while (sp.size() > 1 && (sp.back() == '"' || sp.back() == '\'')) sp.pop_back();
        int idx = -1;
        for (size_t k = 0; k < names.size(); ++k) {
            if (names[k] == sp) { idx = static_cast<int>(k); break; }
        }
        if (idx < 0) {
            idx = static_cast<int>(names.size());
            names.push_back(sp);
        }
        fl.species = idx;
        flowers.push_back(fl);
    }
    if (flowers.size() != 150) {
        std::cerr << "expected 150 flowers, got " << flowers.size() << "\n";
        std::exit(1);
    }
    return flowers;
}

// Reads a file with a header and one integer per line.
std::vector<int> read_numbers(const std::string& path) {
    std::ifstream in(path.c_str());
    if (!in) {
        std::cerr << "cannot open " << path << "\n";
        std::exit(1);
    }
    std::vector<int> out;
    std::string line;
    std::getline(in, line);  // header
    while (std::getline(in, line)) {
        std::string s = trim(line);
        if (s.empty()) continue;
        out.push_back(std::atoi(s.c_str()));
    }
    return out;
}

// Z-scores the measurements in place (mean, sd with divisor n).
void zscore(std::vector<Flower>& flowers) {
    const size_t n = flowers.size();
    double mean[DIM] = {0, 0, 0, 0};
    for (size_t i = 0; i < n; ++i) {
        for (int j = 0; j < DIM; ++j) mean[j] += flowers[i].x[j];
    }
    for (int j = 0; j < DIM; ++j) mean[j] /= static_cast<double>(n);
    for (size_t i = 0; i < n; ++i) {
        for (int j = 0; j < DIM; ++j) flowers[i].x[j] -= mean[j];
    }
    double var[DIM] = {0, 0, 0, 0};
    for (size_t i = 0; i < n; ++i) {
        for (int j = 0; j < DIM; ++j) var[j] += flowers[i].x[j] * flowers[i].x[j];
    }
    for (int j = 0; j < DIM; ++j) {
        double sd = std::sqrt(var[j] / static_cast<double>(n));
        for (size_t i = 0; i < n; ++i) flowers[i].x[j] /= sd;
    }
}

// Best matching unit: smallest squared distance, ties -> lower node number.
int best_unit(const double* x, const std::vector<double>& w, double* d2_out) {
    int b = -1;
    double best = 0.0;
    for (int k = 0; k < NODES; ++k) {
        double d2 = 0.0;
        for (int j = 0; j < DIM; ++j) {
            double df = x[j] - w[k * DIM + j];
            d2 += df * df;
        }
        if (b < 0 || d2 < best) {
            best = d2;
            b = k;
        }
    }
    if (d2_out != nullptr) *d2_out = best;
    return b;
}

// ---- version 1: plain loops, one thread ----
void train_simple(const std::vector<Flower>& z, const std::vector<int>& order,
                  std::vector<double>& w) {
    const int T = static_cast<int>(order.size());
    for (int t = 0; t < T; ++t) {
        const double* x = z[order[t]].x;
        double frac = static_cast<double>(t) / static_cast<double>(T - 1);
        double alpha = 0.5 * std::pow(0.01 / 0.5, frac);
        double sigma = 3.0 * std::pow(0.5 / 3.0, frac);
        double inv2s2 = 1.0 / (2.0 * sigma * sigma);
        int b = best_unit(x, w, nullptr);
        int br = b / COLS;
        int bc = b % COLS;
        for (int k = 0; k < NODES; ++k) {
            int dr = k / COLS - br;
            int dc = k % COLS - bc;
            int dd = dr * dr + dc * dc;
            double c = alpha * std::exp(-static_cast<double>(dd) * inv2s2);
            for (int j = 0; j < DIM; ++j) {
                double diff = x[j] - w[k * DIM + j];
                w[k * DIM + j] += c * diff;
            }
        }
    }
}

// ---- version 2: OpenMP parallel version ----
void train_fast(const std::vector<Flower>& z, const std::vector<int>& order,
                std::vector<double>& w) {
    const int T = static_cast<int>(order.size());
    const int nthr = omp_get_max_threads();
    std::vector<double> td(nthr, 0.0);
    std::vector<int> tk(nthr, -1);
    for (int t = 0; t < T; ++t) {
        const double* x = z[order[t]].x;
        double frac = static_cast<double>(t) / static_cast<double>(T - 1);
        double alpha = 0.5 * std::pow(0.01 / 0.5, frac);
        double sigma = 3.0 * std::pow(0.5 / 3.0, frac);
        double inv2s2 = 1.0 / (2.0 * sigma * sigma);

        // BMU, in parallel, combined deterministically (min, tie -> lower id)
        #pragma omp parallel
        {
            const int id = omp_get_thread_num();
            double bd = 0.0;
            int bk = -1;
            #pragma omp for schedule(static)
            for (int k = 0; k < NODES; ++k) {
                double d2 = 0.0;
                #pragma omp simd reduction(+:d2)
                for (int j = 0; j < DIM; ++j) {
                    double df = x[j] - w[k * DIM + j];
                    d2 += df * df;
                }
                if (bk < 0 || d2 < bd) {
                    bd = d2;
                    bk = k;
                }
            }
            td[id] = bd;
            tk[id] = bk;
        }
        int b = -1;
        double best = 0.0;
        for (int id = 0; id < nthr; ++id) {
            if (tk[id] < 0) continue;
            if (b < 0 || td[id] < best || (td[id] == best && tk[id] < b)) {
                best = td[id];
                b = tk[id];
            }
        }
        int br = b / COLS;
        int bc = b % COLS;

        // weight update, in parallel (each node is updated independently)
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < NODES; ++k) {
            int dr = k / COLS - br;
            int dc = k % COLS - bc;
            int dd = dr * dr + dc * dc;
            double c = alpha * std::exp(-static_cast<double>(dd) * inv2s2);
            for (int j = 0; j < DIM; ++j) {
                double diff = x[j] - w[k * DIM + j];
                w[k * DIM + j] += c * diff;
            }
        }
    }
}

}  // namespace

int main() {
    std::vector<Flower> raw = read_iris("iris.csv");
    zscore(raw);
    const size_t N = raw.size();

    std::vector<int> start = read_numbers("start.csv");
    std::vector<int> order = read_numbers("order.csv");
    if (static_cast<int>(start.size()) != NODES) {
        std::cerr << "start.csv must have 40 rows, got " << start.size() << "\n";
        return 1;
    }
    for (int i = 0; i < NODES; ++i) {
        if (start[i] < 0 || start[i] >= static_cast<int>(N)) {
            std::cerr << "start row out of range: " << start[i] << "\n";
            return 1;
        }
    }

    std::vector<double> w_simple(NODES * DIM, 0.0);
    std::vector<double> w_fast(NODES * DIM, 0.0);
    for (int k = 0; k < NODES; ++k) {
        for (int j = 0; j < DIM; ++j) {
            w_simple[k * DIM + j] = raw[start[k]].x[j];
            w_fast[k * DIM + j] = raw[start[k]].x[j];
        }
    }

    for (int i = 0; i < static_cast<int>(order.size()); ++i) {
        if (order[i] < 0 || order[i] >= static_cast<int>(N)) {
            std::cerr << "order row out of range: " << order[i] << "\n";
            return 1;
        }
    }

    int threads = omp_get_max_threads();
    train_simple(raw, order, w_simple);
    train_fast(raw, order, w_fast);

    double max_diff = 0.0;
    for (int i = 0; i < NODES * DIM; ++i) {
        double d = std::fabs(w_simple[i] - w_fast[i]);
        if (d > max_diff) max_diff = d;
    }

    // ---- quality measures from the final weights (simple version) ----
    const std::vector<double>& w = w_simple;
    std::vector<int> best_of(N, -1);
    std::vector<int> second_of(N, -1);
    double qe_sum = 0.0;
    std::vector<int> used(NODES, 0);
    int n_species = 0;
    for (size_t i = 0; i < N; ++i) n_species = std::max(n_species, raw[i].species + 1);
    std::vector<std::vector<int>> species_of_node(NODES, std::vector<int>(n_species, 0));
    for (int k = 0; k < NODES; ++k) species_of_node[k].assign(n_species, 0);

    for (size_t i = 0; i < N; ++i) {
        const double* x = raw[i].x;
        // order the nodes by (distance, node number)
        std::array<int, NODES> ord;
        for (int k = 0; k < NODES; ++k) ord[k] = k;
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
            double da = 0.0, db = 0.0;
            for (int j = 0; j < DIM; ++j) {
                double fa = x[j] - w[a * DIM + j];
                double fb = x[j] - w[b * DIM + j];
                da += fa * fa;
                db += fb * fb;
            }
            if (da != db) return da < db;
            return a < b;
        });
        int b1 = ord[0];
        int b2 = ord[1];
        double d2 = 0.0;
        for (int j = 0; j < DIM; ++j) {
            double df = x[j] - w[b1 * DIM + j];
            d2 += df * df;
        }
        best_of[i] = b1;
        second_of[i] = b2;
        qe_sum += std::sqrt(d2);
        used[b1] = 1;
        species_of_node[b1][raw[i].species] += 1;
    }

    double qe = qe_sum / static_cast<double>(N);

    int non_neighbour = 0;
    for (size_t i = 0; i < N; ++i) {
        int b1 = best_of[i], b2 = second_of[i];
        int dr = std::abs(b1 / COLS - b2 / COLS);
        int dc = std::abs(b1 % COLS - b2 % COLS);
        if (!(dr <= 1 && dc <= 1)) ++non_neighbour;
    }
    double te = static_cast<double>(non_neighbour) / static_cast<double>(N);

    int nodes_used = 0;
    for (int k = 0; k < NODES; ++k) nodes_used += used[k];

    int pure = 0;
    for (size_t i = 0; i < N; ++i) {
        const std::vector<int>& cnt = species_of_node[best_of[i]];
        int mx = *std::max_element(cnt.begin(), cnt.end());
        if (cnt[raw[i].species] == mx) ++pure;
    }
    double purity = static_cast<double>(pure) / static_cast<double>(N);

    // ---- write the output files ----
    {
        std::FILE* f = std::fopen("weights.csv", "w");
        if (!f) { std::cerr << "cannot write weights.csv\n"; return 1; }
        std::fprintf(f, "node,row,col,w1,w2,w3,w4\n");
        for (int k = 0; k < NODES; ++k) {
            std::fprintf(f, "%d,%d,%d,", k, k / COLS, k % COLS);
            for (int j = 0; j < DIM; ++j) {
                std::fprintf(f, "%.15g", w[k * DIM + j]);
                if (j + 1 < DIM) std::fprintf(f, ",");
            }
            std::fprintf(f, "\n");
        }
        std::fclose(f);
    }
    {
        std::FILE* f = std::fopen("nodes.csv", "w");
        if (!f) { std::cerr << "cannot write nodes.csv\n"; return 1; }
        std::fprintf(f, "flower,node\n");
        for (size_t i = 0; i < N; ++i) std::fprintf(f, "%zu,%d\n", i, best_of[i]);
        std::fclose(f);
    }
    {
        std::FILE* f = std::fopen("results.json", "w");
        if (!f) { std::cerr << "cannot write results.json\n"; return 1; }
        std::fprintf(f, "{\"qe\": %.15g, \"te\": %.15g, \"nodes_used\": %d, "
                        "\"purity\": %.15g, \"max_diff\": %.15g}\n",
                     qe, te, nodes_used, purity, max_diff);
        std::fclose(f);
    }

    std::printf("threads=%d\n", threads);
    std::printf("qe=%.12g te=%.12g nodes_used=%d purity=%.12g max_diff=%.12g\n",
                qe, te, nodes_used, purity, max_diff);
    return 0;
}
