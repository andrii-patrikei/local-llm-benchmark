#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

struct Point {
    double a = 0.0;
    double b = 0.0;
};

struct Recording {
    int id = 0;
    std::string kind;
    std::vector<Point> steps;
};

static std::vector<std::string> splitCsv(const std::string& line) {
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
    return parts;
}

static std::vector<int> readIdFile(const std::string& filename) {
    std::ifstream in(filename);
    std::string line;
    std::vector<int> vals;
    if (!std::getline(in, line)) return vals;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto parts = splitCsv(line);
        if (!parts.empty() && !parts[0].empty()) {
            vals.push_back(std::stoi(parts[0]));
        }
    }
    return vals;
}

static bool allowedCell(int i, int j, int n) {
    long long lhs = 5LL * std::llabs(static_cast<long long>(i) * (n - 1) - static_cast<long long>(j) * 47LL);
    long long rhs = 47LL * (n - 1);
    return lhs <= rhs;
}

struct DTWResult {
    double dist = 0.0;
    std::vector<Point> mean; // size 48
};

static DTWResult computeDTW(const std::vector<Point>& w, const std::vector<Point>& x) {
    const int n = static_cast<int>(x.size());
    const double INF = std::numeric_limits<double>::infinity();
    std::vector<std::vector<double>> S(48, std::vector<double>(static_cast<std::size_t>(n), INF));
    for (int i = 0; i < 48; ++i) {
        for (int j = 0; j < n; ++j) {
            if (!allowedCell(i, j, n)) continue;
            double da = w[static_cast<std::size_t>(i)].a - x[static_cast<std::size_t>(j)].a;
            double db = w[static_cast<std::size_t>(i)].b - x[static_cast<std::size_t>(j)].b;
            double cost = da * da + db * db;
            if (i == 0 && j == 0) {
                S[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = cost;
            } else {
                double best = INF;
                if (i > 0 && j > 0 && allowedCell(i - 1, j - 1, n)) {
                    best = std::min(best, S[static_cast<std::size_t>(i - 1)][static_cast<std::size_t>(j - 1)]);
                }
                if (i > 0 && allowedCell(i - 1, j, n)) {
                    best = std::min(best, S[static_cast<std::size_t>(i - 1)][static_cast<std::size_t>(j)]);
                }
                if (j > 0 && allowedCell(i, j - 1, n)) {
                    best = std::min(best, S[static_cast<std::size_t>(i)][static_cast<std::size_t>(j - 1)]);
                }
                if (best == INF) {
                    S[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = INF;
                } else {
                    S[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = cost + best;
                }
            }
        }
    }
    DTWResult res;
    res.dist = std::sqrt(S[47][static_cast<std::size_t>(n - 1)]);
    res.mean.assign(48, Point{0.0, 0.0});
    std::vector<int> counts(48, 0);
    std::vector<Point> sums(48, Point{0.0, 0.0});
    int i = 47;
    int j = n - 1;
    while (true) {
        sums[static_cast<std::size_t>(i)].a += x[static_cast<std::size_t>(j)].a;
        sums[static_cast<std::size_t>(i)].b += x[static_cast<std::size_t>(j)].b;
        counts[static_cast<std::size_t>(i)] += 1;
        if (i == 0 && j == 0) break;
        // Choose predecessor with smallest S, tie order: (i-1,j-1), (i-1,j), (i,j-1)
        bool found = false;
        double bestVal = INF;
        int bi = -1;
        int bj = -1;
        if (i > 0 && j > 0 && allowedCell(i - 1, j - 1, n)) {
            double v = S[static_cast<std::size_t>(i - 1)][static_cast<std::size_t>(j - 1)];
            if (!found || v < bestVal) { found = true; bestVal = v; bi = i - 1; bj = j - 1; }
        }
        if (i > 0 && allowedCell(i - 1, j, n)) {
            double v = S[static_cast<std::size_t>(i - 1)][static_cast<std::size_t>(j)];
            if (!found || v < bestVal) { found = true; bestVal = v; bi = i - 1; bj = j; }
        }
        if (j > 0 && allowedCell(i, j - 1, n)) {
            double v = S[static_cast<std::size_t>(i)][static_cast<std::size_t>(j - 1)];
            if (!found || v < bestVal) { found = true; bestVal = v; bi = i; bj = j - 1; }
        }
        if (!found) break;
        i = bi;
        j = bj;
    }
    for (int k = 0; k < 48; ++k) {
        if (counts[static_cast<std::size_t>(k)] > 0) {
            res.mean[static_cast<std::size_t>(k)].a = sums[static_cast<std::size_t>(k)].a / counts[static_cast<std::size_t>(k)];
            res.mean[static_cast<std::size_t>(k)].b = sums[static_cast<std::size_t>(k)].b / counts[static_cast<std::size_t>(k)];
        } else {
            res.mean[static_cast<std::size_t>(k)] = Point{0.0, 0.0};
        }
    }
    return res;
}

int main() {
    std::ifstream in("recordings.csv");
    if (!in) return 1;
    std::string line;
    if (!std::getline(in, line)) return 1;
    std::vector<Recording> recs(90);
    for (auto& r : recs) r.id = -1;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto parts = splitCsv(line);
        if (parts.size() != 5) continue;
        int id = std::stoi(parts[0]);
        int step = std::stoi(parts[2]);
        double a = std::stod(parts[3]);
        double b = std::stod(parts[4]);
        if (id < 0 || id >= 90) continue;
        if (recs[static_cast<std::size_t>(id)].id == -1) {
            recs[static_cast<std::size_t>(id)].id = id;
            recs[static_cast<std::size_t>(id)].kind = parts[1];
        }
        if (static_cast<int>(recs[static_cast<std::size_t>(id)].steps.size()) <= step) {
            recs[static_cast<std::size_t>(id)].steps.resize(static_cast<std::size_t>(step) + 1);
        }
        recs[static_cast<std::size_t>(id)].steps[static_cast<std::size_t>(step)] = Point{a, b};
    }

    std::vector<int> start = readIdFile("start.csv");
    std::vector<int> order = readIdFile("order.csv");

    // Initialize weights
    std::vector<std::vector<Point>> weights(20, std::vector<Point>(48));
    for (int k = 0; k < 20; ++k) {
        const std::vector<Point>& r = recs[static_cast<std::size_t>(start[static_cast<std::size_t>(k)])].steps;
        int n = static_cast<int>(r.size());
        for (int i = 0; i < 48; ++i) {
            if (n == 1) {
                weights[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)] = r[0];
            } else {
                double pos = static_cast<double>(i) * (n - 1) / 47.0;
                int lo = static_cast<int>(std::floor(pos));
                if (lo >= n - 1) {
                    weights[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)] = r[static_cast<std::size_t>(n - 1)];
                } else {
                    double frac = pos - lo;
                    double a = r[static_cast<std::size_t>(lo)].a + frac * (r[static_cast<std::size_t>(lo + 1)].a - r[static_cast<std::size_t>(lo)].a);
                    double b = r[static_cast<std::size_t>(lo)].b + frac * (r[static_cast<std::size_t>(lo + 1)].b - r[static_cast<std::size_t>(lo)].b);
                    weights[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)] = Point{a, b};
                }
            }
        }
    }

    // Train
    for (int t = 0; t < 3600; ++t) {
        const std::vector<Point>& x = recs[static_cast<std::size_t>(order[static_cast<std::size_t>(t)])].steps;
        std::vector<DTWResult> results(20);
#pragma omp parallel for schedule(static)
        for (int k = 0; k < 20; ++k) {
            results[static_cast<std::size_t>(k)] = computeDTW(weights[static_cast<std::size_t>(k)], x);
        }
        int best = 0;
        double bestDist = results[0].dist;
        for (int k = 1; k < 20; ++k) {
            if (results[static_cast<std::size_t>(k)].dist < bestDist) {
                bestDist = results[static_cast<std::size_t>(k)].dist;
                best = k;
            }
        }
        double u = static_cast<double>(t) / 3599.0;
        double alpha = 0.5 * std::pow(0.02 / 0.5, u);
        double sigma = 2.5 * std::pow(0.4 / 2.5, u);
        int bestRow = best / 5;
        int bestCol = best % 5;
        for (int k = 0; k < 20; ++k) {
            int row = k / 5;
            int col = k % 5;
            double dr = static_cast<double>(row - bestRow);
            double dc = static_cast<double>(col - bestCol);
            double d2 = dr * dr + dc * dc;
            double h = std::exp(-d2 / (2.0 * sigma * sigma));
            double factor = alpha * h;
            for (int i = 0; i < 48; ++i) {
                weights[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)].a += factor * (results[static_cast<std::size_t>(k)].mean[static_cast<std::size_t>(i)].a - weights[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)].a);
                weights[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)].b += factor * (results[static_cast<std::size_t>(k)].mean[static_cast<std::size_t>(i)].b - weights[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)].b);
            }
        }
    }

    // Final evaluation
    std::vector<int> bestNodes(90, 0);
    std::vector<int> secondNodes(90, 0);
    std::vector<double> bestDists(90, 0.0);
    double qeSum = 0.0;
    int teCount = 0;
    std::vector<int> used(20, 0);
    // For purity: per node, count kinds
    // Collect kinds per node
    std::vector<std::vector<std::string>> kindsPerNode(20);
    for (int r = 0; r < 90; ++r) {
        std::vector<double> dists(20);
#pragma omp parallel for schedule(static)
        for (int k = 0; k < 20; ++k) {
            dists[static_cast<std::size_t>(k)] = computeDTW(weights[static_cast<std::size_t>(k)], recs[static_cast<std::size_t>(r)].steps).dist;
        }
        // best and second by (dist, node)
        int best = 0;
        for (int k = 1; k < 20; ++k) {
            if (dists[static_cast<std::size_t>(k)] < dists[static_cast<std::size_t>(best)]) best = k;
        }
        int second = -1;
        for (int k = 0; k < 20; ++k) {
            if (k == best) continue;
            if (second == -1 || dists[static_cast<std::size_t>(k)] < dists[static_cast<std::size_t>(second)]) second = k;
        }
        bestNodes[static_cast<std::size_t>(r)] = best;
        secondNodes[static_cast<std::size_t>(r)] = second;
        bestDists[static_cast<std::size_t>(r)] = dists[static_cast<std::size_t>(best)];
        qeSum += dists[static_cast<std::size_t>(best)];
        int br = best / 5; int bc = best % 5;
        int sr = second / 5; int sc = second % 5;
        int dr = std::abs(br - sr);
        int dc = std::abs(bc - sc);
        bool neighbour = (dr + dc == 1);
        if (!neighbour) ++teCount;
        used[static_cast<std::size_t>(best)] = 1;
        kindsPerNode[static_cast<std::size_t>(best)].push_back(recs[static_cast<std::size_t>(r)].kind);
    }
    double qe = qeSum / 90.0;
    double te = static_cast<double>(teCount) / 90.0;
    int nodes_used = 0;
    for (int v : used) if (v) ++nodes_used;
    int purityCount = 0;
    for (int k = 0; k < 20; ++k) {
        if (kindsPerNode[static_cast<std::size_t>(k)].empty()) continue;
        // max frequency
        int bestFreq = 0;
        std::vector<std::string> uniq = kindsPerNode[static_cast<std::size_t>(k)];
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        for (const auto& kind : uniq) {
            int cnt = 0;
            for (const auto& s : kindsPerNode[static_cast<std::size_t>(k)]) if (s == kind) ++cnt;
            if (cnt > bestFreq) bestFreq = cnt;
        }
        purityCount += bestFreq;
    }
    double purity = static_cast<double>(purityCount) / 90.0;

    // Write weights.csv
    {
        std::ofstream out("weights.csv");
        out << "node,step,a,b\n";
        out << std::fixed << std::setprecision(15);
        for (int k = 0; k < 20; ++k) {
            for (int i = 0; i < 48; ++i) {
                out << k << ',' << i << ',' << weights[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)].a << ',' << weights[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)].b << '\n';
            }
        }
    }
    {
        std::ofstream out("nodes.csv");
        out << "recording,node,distance\n";
        out << std::fixed << std::setprecision(15);
        for (int r = 0; r < 90; ++r) {
            out << r << ',' << bestNodes[static_cast<std::size_t>(r)] << ',' << bestDists[static_cast<std::size_t>(r)] << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << std::fixed << std::setprecision(15);
        out << "{\"qe\": " << qe << ", \"te\": " << te << ", \"nodes_used\": " << nodes_used << ", \"purity\": " << purity << "}\n";
    }
    return 0;
}
