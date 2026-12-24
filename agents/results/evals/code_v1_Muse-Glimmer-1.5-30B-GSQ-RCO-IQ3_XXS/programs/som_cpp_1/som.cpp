#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <omp.h>

static std::vector<std::string> splitCsv(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    bool inQuotes = false;
    for (char c : line) {
        if (c == '"') {
            inQuotes = !inQuotes;
        } else if (c == ',' && !inQuotes) {
            fields.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    fields.push_back(cur);
    return fields;
}

static std::vector<int> readIndexFile(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        std::cerr << "Cannot open " << path << '\n';
        std::exit(1);
    }
    std::string line;
    std::vector<int> vals;
    if (!std::getline(in, line)) {
        std::cerr << "Empty file " << path << '\n';
        std::exit(1);
    }
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        vals.push_back(std::stoi(line));
    }
    return vals;
}

struct Flower {
    double v[4];
    std::string species;
};

static std::vector<Flower> readIris(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        std::cerr << "Cannot open " << path << '\n';
        std::exit(1);
    }
    std::string line;
    if (!std::getline(in, line)) {
        std::cerr << "Empty iris.csv\n";
        std::exit(1);
    }
    std::vector<Flower> flowers;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::vector<std::string> f = splitCsv(line);
        if (f.size() != 5) {
            std::cerr << "Bad iris row: " << line << '\n';
            std::exit(1);
        }
        Flower fl;
        for (int d = 0; d < 4; ++d) fl.v[d] = std::stod(f[d]);
        fl.species = f[4];
        flowers.push_back(fl);
    }
    return flowers;
}

static std::vector<double> initialWeights(const std::vector<Flower>& data,
                                         const std::vector<int>& start) {
    std::vector<double> w(40 * 4);
    for (int k = 0; k < 40; ++k) {
        for (int d = 0; d < 4; ++d) w[k * 4 + d] = data[start[k]].v[d];
    }
    return w;
}

static std::vector<double> trainSimple(const std::vector<Flower>& data,
                                      const std::vector<int>& start,
                                      const std::vector<int>& order) {
    std::vector<double> w = initialWeights(data, start);
    for (int t = 0; t < 10000; ++t) {
        const double* x = data[order[t]].v;
        int best = 0;
        double bestDist = 0.0;
        for (int k = 0; k < 40; ++k) {
            double dist = 0.0;
            for (int d = 0; d < 4; ++d) {
                double diff = x[d] - w[k * 4 + d];
                dist += diff * diff;
            }
            if (k == 0 || dist < bestDist) {
                best = k;
                bestDist = dist;
            }
        }
        double frac = static_cast<double>(t) / 9999.0;
        double alpha = 0.5 * std::pow(0.01 / 0.5, frac);
        double sigma = 3.0 * std::pow(0.5 / 3.0, frac);
        int brow = best / 5;
        int bcol = best % 5;
        double denom = 2.0 * sigma * sigma;
        for (int k = 0; k < 40; ++k) {
            int dr = k / 5 - brow;
            int dc = k % 5 - bcol;
            double d2 = static_cast<double>(dr * dr + dc * dc);
            double factor = alpha * std::exp(-d2 / denom);
            for (int d = 0; d < 4; ++d) {
                w[k * 4 + d] += factor * (x[d] - w[k * 4 + d]);
            }
        }
    }
    return w;
}

static std::vector<double> trainFast(const std::vector<Flower>& data,
                                    const std::vector<int>& start,
                                    const std::vector<int>& order) {
    std::vector<double> w = initialWeights(data, start);
    for (int t = 0; t < 10000; ++t) {
        const double* x = data[order[t]].v;
        int best = 0;
        double bestDist = 0.0;
        // Parallel best-match search; each thread keeps its own best,
        // then combine in increasing order so ties keep the lower node.
        int localBest[64];
        double localDist[64];
        int nthreads = 0;
#pragma omp parallel
        {
            int tid = omp_get_thread_num();
            int nb = omp_get_num_threads();
            int chunk = (40 + nb - 1) / nb;
            int lo = tid * chunk;
            int hi = std::min(40, lo + chunk);
            int lb = -1;
            double ld = 0.0;
            for (int k = lo; k < hi; ++k) {
                double dist = 0.0;
                for (int d = 0; d < 4; ++d) {
                    double diff = x[d] - w[k * 4 + d];
                    dist += diff * diff;
                }
                if (lb == -1 || dist < ld) {
                    lb = k;
                    ld = dist;
                }
            }
            localBest[tid] = lb;
            localDist[tid] = ld;
            nthreads = nb;
        }
        best = -1;
        bestDist = 0.0;
        for (int i = 0; i < nthreads; ++i) {
            if (localBest[i] != -1 && (best == -1 || localDist[i] < bestDist)) {
                best = localBest[i];
                bestDist = localDist[i];
            }
        }
        double frac = static_cast<double>(t) / 9999.0;
        double alpha = 0.5 * std::pow(0.01 / 0.5, frac);
        double sigma = 3.0 * std::pow(0.5 / 3.0, frac);
        int brow = best / 5;
        int bcol = best % 5;
        double denom = 2.0 * sigma * sigma;
        // Node updates are independent: parallelise over nodes.
#pragma omp parallel for schedule(static)
        for (int k = 0; k < 40; ++k) {
            int dr = k / 5 - brow;
            int dc = k % 5 - bcol;
            double d2 = static_cast<double>(dr * dr + dc * dc);
            double factor = alpha * std::exp(-d2 / denom);
            double* wk = &w[k * 4];
            for (int d = 0; d < 4; ++d) {
                wk[d] += factor * (x[d] - wk[d]);
            }
        }
    }
    return w;
}

int main() {
    std::vector<Flower> raw = readIris("iris.csv");
    std::vector<int> start = readIndexFile("start.csv");
    std::vector<int> order = readIndexFile("order.csv");
    if (raw.size() != 150 || start.size() != 40 || order.size() != 10000) {
        std::cerr << "Unexpected sizes: " << raw.size() << ' ' << start.size()
                  << ' ' << order.size() << '\n';
        return 1;
    }

    // Z-score, population standard deviation (divide by n).
    std::vector<Flower> data = raw;
    for (int d = 0; d < 4; ++d) {
        double mean = 0.0;
        for (const Flower& f : raw) mean += f.v[d];
        mean /= static_cast<double>(raw.size());
        double var = 0.0;
        for (const Flower& f : raw) {
            double diff = f.v[d] - mean;
            var += diff * diff;
        }
        var /= static_cast<double>(raw.size());
        double sd = std::sqrt(var);
        for (Flower& f : data) f.v[d] = (f.v[d] - mean) / sd;
    }

    std::vector<double> wSimple = trainSimple(data, start, order);
    std::vector<double> wFast = trainFast(data, start, order);

    double maxDiff = 0.0;
    for (std::size_t i = 0; i < wSimple.size(); ++i) {
        double diff = std::fabs(wSimple[i] - wFast[i]);
        if (diff > maxDiff) maxDiff = diff;
    }

    const std::vector<double>& w = wFast;

    // Best and second-best per flower.
    std::vector<int> bestNode(150, 0);
    std::vector<int> secondNode(150, 0);
    double qeSum = 0.0;
    int teCount = 0;
    std::vector<bool> used(40, false);
    std::vector<std::vector<std::string>> perNode(40);
    for (int i = 0; i < 150; ++i) {
        int b1 = -1;
        int b2 = -1;
        double d1 = 0.0;
        double d2 = 0.0;
        for (int k = 0; k < 40; ++k) {
            double dist = 0.0;
            for (int d = 0; d < 4; ++d) {
                double diff = data[i].v[d] - w[k * 4 + d];
                dist += diff * diff;
            }
            if (b1 == -1 || dist < d1) {
                b2 = b1;
                d2 = d1;
                b1 = k;
                d1 = dist;
            } else if (b2 == -1 || dist < d2) {
                b2 = k;
                d2 = dist;
            }
        }
        bestNode[i] = b1;
        secondNode[i] = b2;
        qeSum += std::sqrt(d1);
        used[b1] = true;
        perNode[b1].push_back(data[i].species);
        int dr = std::abs(b1 / 5 - b2 / 5);
        int dc = std::abs(b1 % 5 - b2 % 5);
        if (dr > 1 || dc > 1) ++teCount;
    }
    int nodesUsed = 0;
    for (bool u : used) if (u) ++nodesUsed;
    int purityCount = 0;
    for (int k = 0; k < 40; ++k) {
        if (perNode[k].empty()) continue;
        // Most frequent species in this node.
        std::string bestSpecies = perNode[k][0];
        int bestCount = 0;
        for (const std::string& s : perNode[k]) {
            int cnt = 0;
            for (const std::string& other : perNode[k]) if (other == s) ++cnt;
            if (cnt > bestCount) {
                bestCount = cnt;
                bestSpecies = s;
            }
        }
        (void)bestSpecies;
        purityCount += bestCount;
    }
    double qe = qeSum / 150.0;
    double te = static_cast<double>(teCount) / 150.0;
    double purity = static_cast<double>(purityCount) / 150.0;

    {
        std::ofstream out("weights.csv");
        out << "node,row,col,w1,w2,w3,w4\n";
        out << std::setprecision(17);
        for (int k = 0; k < 40; ++k) {
            out << k << ',' << (k / 5) << ',' << (k % 5) << ','
                << w[k * 4 + 0] << ',' << w[k * 4 + 1] << ','
                << w[k * 4 + 2] << ',' << w[k * 4 + 3] << '\n';
        }
    }
    {
        std::ofstream out("nodes.csv");
        out << "flower,node\n";
        for (int i = 0; i < 150; ++i) out << i << ',' << bestNode[i] << '\n';
    }
    {
        std::ofstream out("results.json");
        out << std::setprecision(17);
        out << "{\"qe\": " << qe << ", \"te\": " << te
            << ", \"nodes_used\": " << nodesUsed << ", \"purity\": " << purity
            << ", \"max_diff\": " << maxDiff << "}\n";
    }
    return 0;
}
