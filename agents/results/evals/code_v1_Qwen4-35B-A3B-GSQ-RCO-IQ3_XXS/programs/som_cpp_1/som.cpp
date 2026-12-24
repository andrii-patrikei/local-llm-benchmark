// Self-organizing map (Kohonen) for the iris data.
// Reads iris.csv, start.csv, order.csv.
// Trains the map twice (plain-loop version and OpenMP version), compares them
// and writes weights.csv, nodes.csv, results.json.
//
// Build:  g++ -O2 -std=c++17 -Wall -Wextra -fopenmp som.cpp -o som

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <omp.h>

namespace {

const int NFLOW   = 150;                 // number of flowers
const int NMEAS   = 4;                   // number of measurements
const int NROWS   = 8;                   // map rows
const int NCOLS   = 5;                   // map columns
const int NNODES  = NROWS * NCOLS;       // 40 nodes
const int NSTEPS  = 10000;               // training steps
const double ALPHA0 = 0.5;
const double ALPHA1 = 0.01;
const double SIGMA0 = 3.0;
const double SIGMA1 = 0.5;
const double LAST   = 9999.0;            // t goes from 0 to 9999

struct Flower {
    double x[NMEAS];
    std::string species;
};

// ---- small helpers -------------------------------------------------------

std::string trim(const std::string& s) {
    std::string::size_type a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return std::string();
    std::string::size_type b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::string stripQuotes(const std::string& s) {
    std::string t = trim(s);
    if (t.size() >= 2 && t.front() == '"' && t.back() == '"') {
        t = t.substr(1, t.size() - 2);
    }
    return t;
}

std::vector<std::string> splitLine(const std::string& line) {
    std::vector<std::string> out;
    std::string cur;
    bool inQuote = false;
    for (std::string::size_type i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (c == '"') { inQuote = !inQuote; continue; }
        if (c == ',' && !inQuote) { out.push_back(cur); cur.clear(); }
        else cur += c;
    }
    out.push_back(cur);
    return out;
}

std::string skipHeader(std::istream& in) {
    std::string line;
    if (!std::getline(in, line)) {
        std::cerr << "error: file is empty\n";
        std::exit(1);
    }
    return line;
}

std::vector<Flower> readIris(const std::string& path) {
    std::ifstream in(path.c_str());
    if (!in) {
        std::cerr << "error: cannot open " << path << "\n";
        std::exit(1);
    }
    skipHeader(in);
    std::vector<Flower> data;
    std::string line;
    while (std::getline(in, line)) {
        if (trim(line).empty()) continue;
        std::vector<std::string> f = splitLine(line);
        if (f.size() < 5) {
            std::cerr << "error: bad line: " << line << "\n";
            std::exit(1);
        }
        Flower fl;
        for (int j = 0; j < NMEAS; ++j) fl.x[j] = std::strtod(f[j].c_str(), nullptr);
        fl.species = stripQuotes(f[4]);
        data.push_back(fl);
    }
    if (static_cast<int>(data.size()) != NFLOW) {
        std::cerr << "error: iris.csv has " << data.size() << " flowers\n";
        std::exit(1);
    }
    return data;
}

std::vector<int> readNumbers(const std::string& path, int expected) {
    std::ifstream in(path.c_str());
    if (!in) {
        std::cerr << "error: cannot open " << path << "\n";
        std::exit(1);
    }
    skipHeader(in);
    std::vector<int> v;
    std::string line;
    while (std::getline(in, line)) {
        std::string t = trim(line);
        if (t.empty()) continue;
        v.push_back(std::atoi(t.c_str()));
    }
    if (static_cast<int>(v.size()) != expected) {
        std::cerr << "error: " << path << " has " << v.size() << " numbers\n";
        std::exit(1);
    }
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (v[i] < 0 || v[i] >= NFLOW) {
            std::cerr << "error: " << path << " row out of range\n";
            std::exit(1);
        }
    }
    return v;
}

void zscore(const std::vector<Flower>& raw, std::vector<Flower>& out) {
    out.assign(raw.size(), Flower());
    double mean[NMEAS] = {0.0, 0.0, 0.0, 0.0};
    for (int i = 0; i < NFLOW; ++i) {
        for (int j = 0; j < NMEAS; ++j) mean[j] += raw[i].x[j];
    }
    for (int j = 0; j < NMEAS; ++j) mean[j] /= static_cast<double>(NFLOW);
    double sd[NMEAS] = {0.0, 0.0, 0.0, 0.0};
    for (int i = 0; i < NFLOW; ++i) {
        for (int j = 0; j < NMEAS; ++j) {
            double d = raw[i].x[j] - mean[j];
            sd[j] += d * d;
        }
    }
    for (int j = 0; j < NMEAS; ++j) sd[j] = std::sqrt(sd[j] / static_cast<double>(NFLOW));
    for (int i = 0; i < NFLOW; ++i) {
        out[i].species = raw[i].species;
        for (int j = 0; j < NMEAS; ++j) out[i].x[j] = (raw[i].x[j] - mean[j]) / sd[j];
    }
}

// ---- version 1: plain loops ---------------------------------------------

int bestNodeSimple(const double* x, const double* w) {
    int b = 0;
    double bd = std::numeric_limits<double>::infinity();
    for (int k = 0; k < NNODES; ++k) {
        double d = 0.0;
        for (int j = 0; j < NMEAS; ++j) {
            double e = x[j] - w[k * NMEAS + j];
            d += e * e;
        }
        if (d < bd) { bd = d; b = k; }
    }
    return b;
}

void trainSimple(const std::vector<Flower>& data, const std::vector<int>& order,
                 std::vector<double>& w) {
    for (int t = 0; t < NSTEPS; ++t) {
        const double* x = data[order[t]].x;
        double r = static_cast<double>(t) / LAST;
        double alpha = ALPHA0 * std::pow(ALPHA1 / ALPHA0, r);
        double sigma = SIGMA0 * std::pow(SIGMA1 / SIGMA0, r);
        double invTwoSigma2 = 1.0 / (2.0 * sigma * sigma);
        int b = bestNodeSimple(x, w.data());
        int brow = b / NCOLS;
        int bcol = b % NCOLS;
        for (int k = 0; k < NNODES; ++k) {
            int dr = k / NCOLS - brow;
            int dc = k % NCOLS - bcol;
            double d2 = static_cast<double>(dr * dr + dc * dc);
            double h = alpha * std::exp(-d2 * invTwoSigma2);
            for (int j = 0; j < NMEAS; ++j) {
                w[k * NMEAS + j] += h * (x[j] - w[k * NMEAS + j]);
            }
        }
    }
}

// ---- version 2: OpenMP --------------------------------------------------

int bestNodeFast(const double* x, const double* w, int nthreads) {
    std::vector<int> bidx(nthreads);
    std::vector<double> bdist(nthreads);
#pragma omp parallel for schedule(static)
    for (int th = 0; th < nthreads; ++th) {
        int lo = th * NNODES / nthreads;
        int hi = (th + 1) * NNODES / nthreads;
        double bd = 0.0;
        int bk = lo;
        for (int k = lo; k < hi; ++k) {
            double d = 0.0;
            for (int j = 0; j < NMEAS; ++j) {
                double e = x[j] - w[k * NMEAS + j];
                d += e * e;
            }
            if (k == lo || d < bd) { bd = d; bk = k; }
        }
        bidx[th] = bk;
        bdist[th] = bd;
    }
    int b = bidx[0];
    double bd = bdist[0];
    for (int th = 1; th < nthreads; ++th) {
        if (bdist[th] < bd) { bd = bdist[th]; b = bidx[th]; }
    }
    return b;
}

void trainFast(const std::vector<Flower>& data, const std::vector<int>& order,
               std::vector<double>& w, int nthreads) {
    for (int t = 0; t < NSTEPS; ++t) {
        const double* x = data[order[t]].x;
        double r = static_cast<double>(t) / LAST;
        double alpha = ALPHA0 * std::pow(ALPHA1 / ALPHA0, r);
        double sigma = SIGMA0 * std::pow(SIGMA1 / SIGMA0, r);
        double invTwoSigma2 = 1.0 / (2.0 * sigma * sigma);
        int b = bestNodeFast(x, w.data(), nthreads);
        int brow = b / NCOLS;
        int bcol = b % NCOLS;
#pragma omp parallel for schedule(static)
        for (int k = 0; k < NNODES; ++k) {
            int dr = k / NCOLS - brow;
            int dc = k % NCOLS - bcol;
            double d2 = static_cast<double>(dr * dr + dc * dc);
            double h = alpha * std::exp(-d2 * invTwoSigma2);
            for (int j = 0; j < NMEAS; ++j) {
                w[k * NMEAS + j] += h * (x[j] - w[k * NMEAS + j]);
            }
        }
    }
}

}  // namespace

int main() {
    std::vector<Flower> raw = readIris("iris.csv");
    std::vector<Flower> data;
    zscore(raw, data);

    std::vector<int> start = readNumbers("start.csv", NNODES);
    std::vector<int> order = readNumbers("order.csv", NSTEPS);

    std::vector<double> wSimple(NNODES * NMEAS, 0.0);
    std::vector<double> wFast(NNODES * NMEAS, 0.0);
    for (int k = 0; k < NNODES; ++k) {
        for (int j = 0; j < NMEAS; ++j) {
            wSimple[k * NMEAS + j] = data[start[k]].x[j];
            wFast[k * NMEAS + j] = data[start[k]].x[j];
        }
    }

    int nthreads = omp_get_max_threads();
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 16) nthreads = 16;

    trainSimple(data, order, wSimple);
    trainFast(data, order, wFast, nthreads);

    double maxDiff = 0.0;
    for (int i = 0; i < NNODES * NMEAS; ++i) {
        double d = std::fabs(wSimple[i] - wFast[i]);
        if (d > maxDiff) maxDiff = d;
    }
    const std::vector<double>& w = wFast;

    // ---- quality measures ------------------------------------------------
    std::vector<int> best(NFLOW, 0);
    std::vector<int> second(NFLOW, 0);
    double sumDist = 0.0;
    for (int i = 0; i < NFLOW; ++i) {
        int b = bestNodeSimple(data[i].x, w.data());
        best[i] = b;
        double bd = 0.0;
        for (int j = 0; j < NMEAS; ++j) {
            double e = data[i].x[j] - w[b * NMEAS + j];
            bd += e * e;
        }
        sumDist += std::sqrt(bd);
        // second best node: smallest distance among the other nodes
        int s = -1;
        double sd = 0.0;
        for (int k = 0; k < NNODES; ++k) {
            if (k == b) continue;
            double d = 0.0;
            for (int j = 0; j < NMEAS; ++j) {
                double e = data[i].x[j] - w[k * NMEAS + j];
                d += e * e;
            }
            if (s < 0 || d < sd) { sd = d; s = k; }
        }
        second[i] = s;
    }
    double qe = sumDist / static_cast<double>(NFLOW);

    int notNeighbour = 0;
    for (int i = 0; i < NFLOW; ++i) {
        int dr = best[i] / NCOLS - second[i] / NCOLS;
        int dc = best[i] % NCOLS - second[i] % NCOLS;
        if (std::abs(dr) > 1 || std::abs(dc) > 1) ++notNeighbour;
    }
    double te = static_cast<double>(notNeighbour) / static_cast<double>(NFLOW);

    int used[NROWS * NCOLS];
    for (int k = 0; k < NNODES; ++k) used[k] = 0;
    for (int i = 0; i < NFLOW; ++i) used[best[i]] = 1;
    int nodesUsed = 0;
    for (int k = 0; k < NNODES; ++k) nodesUsed += used[k];

    // purity: share of flowers that belong to the most frequent species of
    // their own node
    int pure = 0;
    for (int i = 0; i < NFLOW; ++i) {
        int node = best[i];
        int total = 0;
        int bestCount = -1;
        int bestSpecies = -1;
        std::vector<int> counts;
        std::vector<std::string> species;
        for (int j = 0; j < NFLOW; ++j) {
            if (best[j] != node) continue;
            int found = -1;
            for (std::size_t s = 0; s < species.size(); ++s) {
                if (species[s] == data[j].species) { found = static_cast<int>(s); break; }
            }
            if (found < 0) {
                species.push_back(data[j].species);
                counts.push_back(1);
                found = static_cast<int>(counts.size()) - 1;
            } else {
                counts[found] += 1;
            }
            total += 1;
            if (counts[found] > bestCount) { bestCount = counts[found]; bestSpecies = found; }
        }
        int mine = -1;
        for (std::size_t s = 0; s < species.size(); ++s) {
            if (species[s] == data[i].species) mine = static_cast<int>(s);
        }
        if (mine >= 0 && bestSpecies == mine && counts[bestSpecies] * 2 >= total) ++pure;
    }
    double purity = static_cast<double>(pure) / static_cast<double>(NFLOW);

    // ---- write output ----------------------------------------------------
    {
        std::FILE* f = std::fopen("weights.csv", "w");
        if (!f) { std::cerr << "error: cannot write weights.csv\n"; return 1; }
        std::fprintf(f, "node,row,col,w1,w2,w3,w4\n");
        for (int k = 0; k < NNODES; ++k) {
            std::fprintf(f, "%d,%d,%d", k, k / NCOLS, k % NCOLS);
            for (int j = 0; j < NMEAS; ++j) std::fprintf(f, ",%.15g", w[k * NMEAS + j]);
            std::fprintf(f, "\n");
        }
        std::fclose(f);
    }
    {
        std::FILE* f = std::fopen("nodes.csv", "w");
        if (!f) { std::cerr << "error: cannot write nodes.csv\n"; return 1; }
        std::fprintf(f, "flower,node\n");
        for (int i = 0; i < NFLOW; ++i) std::fprintf(f, "%d,%d\n", i, best[i]);
        std::fclose(f);
    }
    {
        std::FILE* f = std::fopen("results.json", "w");
        if (!f) { std::cerr << "error: cannot write results.json\n"; return 1; }
        std::fprintf(f, "{\"qe\": %.15g, \"te\": %.15g, \"nodes_used\": %d, "
                        "\"purity\": %.15g, \"max_diff\": %.15g}\n",
                     qe, te, nodesUsed, purity, maxDiff);
        std::fclose(f);
    }

    std::printf("qe=%.12f te=%.6f nodes_used=%d purity=%.6f max_diff=%.3e\n",
                qe, te, nodesUsed, purity, maxDiff);
    return 0;
}
