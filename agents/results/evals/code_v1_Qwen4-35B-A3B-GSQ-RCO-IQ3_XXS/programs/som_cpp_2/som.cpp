// Self-organizing map (SOM) for the iris data.
//
//   g++ -O2 -std=c++17 -Wall -Wextra -fopenmp som.cpp -o som
//   ./som
//
// Only the C++ standard library and OpenMP are used.
//
// Steps
//   1. z-score the four measurements (mean, standard deviation with n = 150).
//   2. 8 x 5 map, node k -> row k / 5, column k % 5, start weights = z of start[k].
//   3. 10000 training steps, one flower per step, order[t].
//   4. The training is run twice: a simple version (plain loops) and a fast
//      version (precomputed node geometry + OpenMP over the nodes).
//   5. Quantisation error, topological error, nodes used, purity, max_diff.
//   6. weights.csv, nodes.csv, results.json.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <omp.h>

static const int Nflowers = 150;
static const int MapRows = 8;
static const int MapCols = 5;
static const int Nnodes = MapRows * MapCols;   // 40
static const int Dim = 4;
static const int Steps = 10000;

struct Flower {
    double z[Dim];
    std::string species;
};

// ---------------------------------------------------------------- helpers

static std::vector<std::string> split_csv(const std::string & line) {
    std::vector<std::string> out;
    std::string cur;
    for (std::size_t i = 0; i < line.size(); ++i) {
        if (line[i] == ',') {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(line[i]);
        }
    }
    out.push_back(cur);
    return out;
}

static std::string clean(const std::string & s) {
    std::size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '"')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '"')) --b;
    return s.substr(a, b - a);
}

static std::vector<int> read_row_numbers(const std::string & path) {
    std::ifstream in(path.c_str());
    if (!in) {
        std::cerr << "cannot open " << path << "\n";
        std::exit(1);
    }
    std::string line;
    std::getline(in, line);                 // header "flower"
    std::vector<int> out;
    while (std::getline(in, line)) {
        std::string s = clean(line);
        if (s.empty()) continue;
        out.push_back(std::atoi(s.c_str()));
    }
    return out;
}

static std::vector<Flower> read_iris(const std::string & path) {
    std::ifstream in(path.c_str());
    if (!in) {
        std::cerr << "cannot open " << path << "\n";
        std::exit(1);
    }
    std::string line;
    std::getline(in, line);                 // header
    std::vector<Flower> flowers;
    double mean[Dim] = {0.0, 0.0, 0.0, 0.0};
    double raw[Nflowers][Dim];
    while (std::getline(in, line)) {
        std::vector<std::string> f = split_csv(line);
        if (f.size() < 5) continue;
        Flower fl;
        for (int j = 0; j < Dim; ++j) {
            raw[flowers.size()][j] = std::atof(f[j].c_str());
            mean[j] += raw[flowers.size()][j];
        }
        fl.species = clean(f[4]);
        flowers.push_back(fl);
    }
    if ((int)flowers.size() != Nflowers) {
        std::cerr << "expected " << Nflowers << " flowers, read " << flowers.size() << "\n";
        std::exit(1);
    }
    for (int j = 0; j < Dim; ++j) mean[j] /= (double)Nflowers;
    for (int j = 0; j < Dim; ++j) {
        double var = 0.0;
        for (int i = 0; i < Nflowers; ++i) {
            double d = raw[i][j] - mean[j];
            var += d * d;
        }
        var /= (double)Nflowers;           // population variance, divide by n
        double sd = std::sqrt(var);
        for (int i = 0; i < Nflowers; ++i) {
            flowers[i].z[j] = (raw[i][j] - mean[j]) / sd;
        }
    }
    return flowers;
}

static void init_weights(const std::vector<Flower> & flowers,
                         const std::vector<int> & start,
                         std::vector<double> & w) {
    w.assign((std::size_t)Nnodes * Dim, 0.0);
    for (int k = 0; k < Nnodes; ++k) {
        const Flower & f = flowers[(std::size_t)start[k]];
        for (int j = 0; j < Dim; ++j) w[(std::size_t)k * Dim + j] = f.z[j];
    }
}

static double squared_distance(const double * x, const double * w) {
    double d = 0.0;
    for (int j = 0; j < Dim; ++j) {
        double e = x[j] - w[j];
        d += e * e;
    }
    return d;
}

// ---------------------------------------------------------------- simple version

static void train_simple(const std::vector<Flower> & flowers,
                         const std::vector<int> & start,
                         const std::vector<int> & order,
                         std::vector<double> & w) {
    init_weights(flowers, start, w);
    for (int t = 0; t < Steps; ++t) {
        const Flower & f = flowers[(std::size_t)order[t]];
        double x[Dim];
        for (int j = 0; j < Dim; ++j) x[j] = f.z[j];

        int b = 0;
        double best = squared_distance(x, &w[0]);
        for (int k = 1; k < Nnodes; ++k) {
            double d = squared_distance(x, &w[(std::size_t)k * Dim]);
            if (d < best) { best = d; b = k; }
        }

        double p = (double)t / (double)(Steps - 1);
        double alpha = 0.5 * std::pow(0.01 / 0.5, p);
        double sigma = 3.0 * std::pow(0.5 / 3.0, p);
        double denom = 2.0 * sigma * sigma;

        int brow = b / MapCols;
        int bcol = b % MapCols;
        for (int k = 0; k < Nnodes; ++k) {
            int dr = k / MapCols - brow;
            int dc = k % MapCols - bcol;
            double d2 = (double)(dr * dr + dc * dc);
            double c = alpha * std::exp(-d2 / denom);
            for (int j = 0; j < Dim; ++j) {
                std::size_t idx = (std::size_t)k * Dim + j;
                w[idx] += c * (x[j] - w[idx]);
            }
        }
    }
}

// ---------------------------------------------------------------- fast version
//
// Same arithmetic, same order of operations (so the result is bit for bit the
// same); the node geometry is tabulated once and the 40 node updates are
// distributed over the OpenMP threads.  Every node update touches only its own
// weights, so the parallel loop is free of races.

static void train_fast(const std::vector<Flower> & flowers,
                       const std::vector<int> & start,
                       const std::vector<int> & order,
                       std::vector<double> & w) {
    init_weights(flowers, start, w);

    // tabulated node geometry: no integer divisions inside the training loop
    int rowOf[Nnodes], colOf[Nnodes];
    for (int k = 0; k < Nnodes; ++k) {
        rowOf[k] = k / MapCols;
        colOf[k] = k % MapCols;
    }

    for (int t = 0; t < Steps; ++t) {
        const Flower & f = flowers[(std::size_t)order[t]];
        double x[Dim];
        for (int j = 0; j < Dim; ++j) x[j] = f.z[j];

        // best matching unit: smallest squared distance, lower number on a tie
        int b = 0;
        double best = squared_distance(x, &w[0]);
        for (int k = 1; k < Nnodes; ++k) {
            double d = squared_distance(x, &w[(std::size_t)k * Dim]);
            if (d < best) { best = d; b = k; }
        }

        double p = (double)t / (double)(Steps - 1);
        double alpha = 0.5 * std::pow(0.01 / 0.5, p);
        double sigma = 3.0 * std::pow(0.5 / 3.0, p);
        double denom = 2.0 * sigma * sigma;
        int brow = rowOf[b];
        int bcol = colOf[b];

        // every node update touches only its own weights, so the nodes can be
        // split over the threads; the arithmetic per node is the same as above.
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < Nnodes; ++k) {
            int dr = rowOf[k] - brow;
            int dc = colOf[k] - bcol;
            double d2 = (double)(dr * dr + dc * dc);
            double c = alpha * std::exp(-d2 / denom);
            for (int j = 0; j < Dim; ++j) {
                std::size_t idx = (std::size_t)k * Dim + j;
                w[idx] += c * (x[j] - w[idx]);
            }
        }
    }
}

// ---------------------------------------------------------------- comparison

static double compare_weights(const std::vector<double> & a, const std::vector<double> & b) {
    double maxdiff = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        double d = std::fabs(a[i] - b[i]);
        if (d > maxdiff) maxdiff = d;
    }
    return maxdiff;
}

// ---------------------------------------------------------------- output

static std::string fmt(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.15g", v);
    return std::string(buf);
}

int main() {
    std::vector<Flower> flowers = read_iris("iris.csv");
    std::vector<int> start = read_row_numbers("start.csv");
    std::vector<int> order = read_row_numbers("order.csv");
    if ((int)start.size() != Nnodes) {
        std::cerr << "start.csv must hold " << Nnodes << " row numbers\n";
        return 1;
    }
    if ((int)order.size() != Steps) {
        std::cerr << "order.csv must hold " << Steps << " row numbers\n";
        return 1;
    }

    std::vector<double> wsimple, wfast;
    train_simple(flowers, start, order, wsimple);
    train_fast(flowers, start, order, wfast);
    double max_diff = compare_weights(wsimple, wfast);

    // the two versions agree; report the fast (OpenMP) weights
    const std::vector<double> & w = wfast;

    // best node and distance of every flower to every node
    std::vector<int> best(Nflowers, 0), second(Nflowers, 0);
    std::vector<double> qe_per(Nflowers, 0.0);
    for (int i = 0; i < Nflowers; ++i) {
        const Flower & f = flowers[(std::size_t)i];
        int b1 = 0, b2 = 0;
        double d1 = squared_distance(f.z, &w[0]);
        double d2 = d1;
        for (int k = 1; k < Nnodes; ++k) {
            double d = squared_distance(f.z, &w[(std::size_t)k * Dim]);
            if (d < d1) { d2 = d1; b2 = b1; d1 = d; b1 = k; }
            else if (d < d2) { d2 = d; b2 = k; }
        }
        best[i] = b1;
        second[i] = b2;
        qe_per[i] = std::sqrt(d1);
    }

    double qe = 0.0;
    for (int i = 0; i < Nflowers; ++i) qe += qe_per[i];
    qe /= (double)Nflowers;

    int te_count = 0;
    for (int i = 0; i < Nflowers; ++i) {
        int br = best[i] / MapCols, bc = best[i] % MapCols;
        int sr = second[i] / MapCols, sc = second[i] % MapCols;
        int dr = br - sr, dc = bc - sc;
        if (dr < 0) dr = -dr;
        if (dc < 0) dc = -dc;
        if (dr > 1 || dc > 1) ++te_count;
    }
    double te = (double)te_count / (double)Nflowers;

    int used[Nnodes];
    for (int k = 0; k < Nnodes; ++k) used[k] = 0;
    for (int i = 0; i < Nflowers; ++i) used[best[i]] = 1;
    int nodes_used = 0;
    for (int k = 0; k < Nnodes; ++k) nodes_used += used[k];

    // purity: share of flowers in the most frequent species of their node
    std::vector<std::vector<std::string> > node_species(Nnodes);
    for (int i = 0; i < Nflowers; ++i) node_species[(std::size_t)best[i]].push_back(flowers[(std::size_t)i].species);
    double purity_sum = 0.0;
    for (int k = 0; k < Nnodes; ++k) {
        if (node_species[k].empty()) continue;
        std::vector<std::string> sorted = node_species[k];
        for (std::size_t a = 1; a < sorted.size(); ++a) {
            for (std::size_t b2 = 0; b2 < a; ++b2) {
                if (sorted[b2] > sorted[a]) {
                    std::string tmp = sorted[a];
                    sorted[a] = sorted[b2];
                    sorted[b2] = tmp;
                }
            }
        }
        std::size_t n = sorted.size();
        std::size_t i2 = 0;
        std::size_t maxrun = 1;
        while (i2 < n) {
            std::size_t j2 = i2 + 1;
            while (j2 < n && sorted[j2] == sorted[i2]) ++j2;
            if (j2 - i2 > maxrun) maxrun = j2 - i2;
            i2 = j2;
        }
        purity_sum += (double)maxrun / (double)n;
    }
    double purity = purity_sum / (double)Nflowers;

    // weights.csv
    {
        std::ofstream out("weights.csv");
        if (!out) { std::cerr << "cannot write weights.csv\n"; return 1; }
        out << "node,row,col,w1,w2,w3,w4\n";
        for (int k = 0; k < Nnodes; ++k) {
            out << k << "," << (k / MapCols) << "," << (k % MapCols) << ",";
            for (int j = 0; j < Dim; ++j) {
                out << fmt(w[(std::size_t)k * Dim + j]);
                if (j + 1 < Dim) out << ",";
            }
            out << "\n";
        }
    }

    // nodes.csv
    {
        std::ofstream out("nodes.csv");
        if (!out) { std::cerr << "cannot write nodes.csv\n"; return 1; }
        out << "flower,node\n";
        for (int i = 0; i < Nflowers; ++i) out << i << "," << best[i] << "\n";
    }

    // results.json
    {
        std::ofstream out("results.json");
        if (!out) { std::cerr << "cannot write results.json\n"; return 1; }
        out << "{\"qe\": " << fmt(qe)
            << ", \"te\": " << fmt(te)
            << ", \"nodes_used\": " << nodes_used
            << ", \"purity\": " << fmt(purity)
            << ", \"max_diff\": " << fmt(max_diff) << "}\n";
    }

    std::cout << "qe=" << fmt(qe) << " te=" << fmt(te)
              << " nodes_used=" << nodes_used
              << " purity=" << fmt(purity)
              << " max_diff=" << fmt(max_diff) << "\n";
    return 0;
}
