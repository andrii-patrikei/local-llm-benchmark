#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

struct Point {
    double a = 0.0;
    double b = 0.0;
};

struct Recording {
    std::string kind;
    std::vector<Point> steps;
};

static bool allowedCell(int i, int j, int n) {
    long long lhs = 5LL * llabs((long long)i * (n - 1) - (long long)j * 47LL);
    long long rhs = 47LL * (n - 1);
    return lhs <= rhs;
}

// Computes DTW distance between node weights w (48 steps) and recording x.
// If needPath, fills pathI/pathJ (parallel arrays) with the backtracked path.
static double dtwDistance(const std::vector<Point>& w,
                          const std::vector<Point>& x,
                          bool needPath,
                          std::vector<int>* pathI,
                          std::vector<int>* pathJ) {
    const int n = (int)x.size();
    const double INF = std::numeric_limits<double>::infinity();
    std::vector<double> S((size_t)48 * (size_t)n, INF);
    for (int i = 0; i < 48; ++i) {
        for (int j = 0; j < n; ++j) {
            if (!allowedCell(i, j, n)) continue;
            double da = w[(size_t)i].a - x[(size_t)j].a;
            double db = w[(size_t)i].b - x[(size_t)j].b;
            double cost = da * da + db * db;
            if (i == 0 && j == 0) {
                S[(size_t)i * (size_t)n + (size_t)j] = cost;
            } else {
                double best = INF;
                if (i > 0 && j > 0 && allowedCell(i - 1, j - 1, n))
                    best = std::min(best, S[(size_t)(i - 1) * (size_t)n + (size_t)(j - 1)]);
                if (i > 0 && allowedCell(i - 1, j, n))
                    best = std::min(best, S[(size_t)(i - 1) * (size_t)n + (size_t)j]);
                if (j > 0 && allowedCell(i, j - 1, n))
                    best = std::min(best, S[(size_t)i * (size_t)n + (size_t)(j - 1)]);
                if (std::isfinite(best))
                    S[(size_t)i * (size_t)n + (size_t)j] = cost + best;
            }
        }
    }
    double dist = std::sqrt(S[(size_t)47 * (size_t)n + (size_t)(n - 1)]);

    if (needPath && pathI && pathJ) {
        pathI->clear();
        pathJ->clear();
        int i = 47;
        int j = n - 1;
        while (true) {
            pathI->push_back(i);
            pathJ->push_back(j);
            if (i == 0 && j == 0) break;
            // Candidates in tie-breaking order: (i-1,j-1), (i-1,j), (i,j-1)
            struct Cand { int ni; int nj; double val; };
            Cand cands[3];
            int cnt = 0;
            if (i > 0 && j > 0 && allowedCell(i - 1, j - 1, n))
                cands[cnt++] = Cand{i - 1, j - 1, S[(size_t)(i - 1) * (size_t)n + (size_t)(j - 1)]};
            if (i > 0 && allowedCell(i - 1, j, n))
                cands[cnt++] = Cand{i - 1, j, S[(size_t)(i - 1) * (size_t)n + (size_t)j]};
            if (j > 0 && allowedCell(i, j - 1, n))
                cands[cnt++] = Cand{i, j - 1, S[(size_t)i * (size_t)n + (size_t)(j - 1)]};
            // Choose smallest; strict < keeps earlier candidate on ties.
            int chosen = 0;
            for (int k = 1; k < cnt; ++k) {
                if (cands[k].val < cands[chosen].val) chosen = k;
            }
            i = cands[chosen].ni;
            j = cands[chosen].nj;
        }
    }
    return dist;
}

static Point interpolate(const Recording& rec, int i) {
    int n = (int)rec.steps.size();
    if (n == 1) return rec.steps[0];
    double pos = (double)i * (double)(n - 1) / 47.0;
    int lo = (int)std::floor(pos);
    if (lo >= n - 1) return rec.steps[(size_t)(n - 1)];
    int hi = lo + 1;
    double frac = pos - (double)lo;
    Point p;
    p.a = rec.steps[(size_t)lo].a + frac * (rec.steps[(size_t)hi].a - rec.steps[(size_t)lo].a);
    p.b = rec.steps[(size_t)lo].b + frac * (rec.steps[(size_t)hi].b - rec.steps[(size_t)lo].b);
    return p;
}

static std::vector<std::string> splitLine(const std::string& line) {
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

int main() {
    // Load recordings.
    std::vector<Recording> recordings(90);
    {
        std::ifstream in("recordings.csv");
        std::string line;
        if (!std::getline(in, line)) return 1; // header
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            auto parts = splitLine(line);
            if (parts.size() < 5) continue;
            int recId = std::stoi(parts[0]);
            int step = std::stoi(parts[2]);
            double a = std::stod(parts[3]);
            double b = std::stod(parts[4]);
            if (recordings[(size_t)recId].steps.size() <= (size_t)step)
                recordings[(size_t)recId].steps.resize((size_t)step + 1);
            recordings[(size_t)recId].kind = parts[1];
            recordings[(size_t)recId].steps[(size_t)step] = Point{a, b};
        }
    }

    // Load start.
    std::vector<int> start(20);
    {
        std::ifstream in("start.csv");
        std::string line;
        int idx = 0;
        if (!std::getline(in, line)) return 1; // header
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            auto parts = splitLine(line);
            for (auto& p : parts) {
                if (p.empty()) continue;
                if (idx < 20) start[(size_t)idx++] = std::stoi(p);
            }
        }
    }

    // Load order.
    std::vector<int> order;
    order.reserve(3600);
    {
        std::ifstream in("order.csv");
        std::string line;
        if (!std::getline(in, line)) return 1; // header
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            auto parts = splitLine(line);
            for (auto& p : parts) {
                if (p.empty()) continue;
                order.push_back(std::stoi(p));
            }
        }
    }

    // Initial weights.
    std::vector<std::vector<Point>> weights(20, std::vector<Point>(48));
    for (int k = 0; k < 20; ++k) {
        const Recording& rec = recordings[(size_t)start[(size_t)k]];
        for (int i = 0; i < 48; ++i) weights[(size_t)k][(size_t)i] = interpolate(rec, i);
    }

    // Training.
    std::vector<double> dists(20);
    std::vector<std::vector<int>> pathI(20), pathJ(20);
    for (int t = 0; t < 3600; ++t) {
        const Recording& x = recordings[(size_t)order[(size_t)t]];
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < 20; ++k) {
            dists[(size_t)k] = dtwDistance(weights[(size_t)k], x.steps, true,
                                           &pathI[(size_t)k], &pathJ[(size_t)k]);
        }
        int best = 0;
        for (int k = 1; k < 20; ++k) {
            if (dists[(size_t)k] < dists[(size_t)best]) best = k;
        }
        double u = (double)t / 3599.0;
        double alpha = 0.5 * std::pow(0.02 / 0.5, u);
        double sigma = 2.5 * std::pow(0.4 / 2.5, u);
        double h[20];
        int brow = best / 5;
        int bcol = best % 5;
        for (int k = 0; k < 20; ++k) {
            int dr = k / 5 - brow;
            int dc = k % 5 - bcol;
            double d2 = (double)(dr * dr + dc * dc);
            h[k] = std::exp(-d2 / (2.0 * sigma * sigma));
        }
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < 20; ++k) {
            double sumA[48] = {};
            double sumB[48] = {};
            int cnt[48] = {};
            const auto& pi = pathI[(size_t)k];
            const auto& pj = pathJ[(size_t)k];
            for (size_t idx = 0; idx < pi.size(); ++idx) {
                int i = pi[idx];
                int j = pj[idx];
                sumA[i] += x.steps[(size_t)j].a;
                sumB[i] += x.steps[(size_t)j].b;
                cnt[i] += 1;
            }
            double factor = alpha * h[k];
            for (int i = 0; i < 48; ++i) {
                if (cnt[i] > 0) {
                    double ma = sumA[i] / (double)cnt[i];
                    double mb = sumB[i] / (double)cnt[i];
                    weights[(size_t)k][(size_t)i].a += factor * (ma - weights[(size_t)k][(size_t)i].a);
                    weights[(size_t)k][(size_t)i].b += factor * (mb - weights[(size_t)k][(size_t)i].b);
                }
            }
        }
    }

    // Final evaluation.
    std::vector<int> bestNode(90);
    std::vector<double> bestDist(90);
    std::vector<int> secondNode(90);
    for (int r = 0; r < 90; ++r) {
        std::vector<std::pair<double, int>> all;
        all.reserve(20);
        for (int k = 0; k < 20; ++k) {
            double d = dtwDistance(weights[(size_t)k], recordings[(size_t)r].steps, false, nullptr, nullptr);
            all.push_back(std::make_pair(d, k));
        }
        std::sort(all.begin(), all.end(),
                  [](const std::pair<double, int>& x, const std::pair<double, int>& y) {
                      if (x.first != y.first) return x.first < y.first;
                      return x.second < y.second;
                  });
        bestNode[(size_t)r] = all[0].second;
        bestDist[(size_t)r] = all[0].first;
        secondNode[(size_t)r] = all[1].second;
    }

    double qe = 0.0;
    for (double d : bestDist) qe += d;
    qe /= 90.0;

    int topoErrors = 0;
    for (int r = 0; r < 90; ++r) {
        int br = bestNode[(size_t)r] / 5;
        int bc = bestNode[(size_t)r] % 5;
        int sr = secondNode[(size_t)r] / 5;
        int sc = secondNode[(size_t)r] % 5;
        bool neighbour = (std::abs(br - sr) + std::abs(bc - sc) == 1);
        if (!neighbour) ++topoErrors;
    }
    double te = (double)topoErrors / 90.0;

    std::vector<bool> used(20, false);
    for (int n : bestNode) used[(size_t)n] = true;
    int nodes_used = 0;
    for (bool u : used) if (u) ++nodes_used;

    // Purity: per node, most frequent kind; on ties pick the kind that
    // appears first when scanning recordings in increasing order.
    double purityNum = 0.0;
    {
        // Count per node per kind.
        std::vector<std::vector<std::string>> kindsPerNode(20);
        std::vector<std::vector<int>> countsPerNode(20);
        for (int r = 0; r < 90; ++r) {
            int node = bestNode[(size_t)r];
            const std::string& kind = recordings[(size_t)r].kind;
            auto& kinds = kindsPerNode[(size_t)node];
            auto& counts = countsPerNode[(size_t)node];
            auto it = std::find(kinds.begin(), kinds.end(), kind);
            if (it == kinds.end()) {
                kinds.push_back(kind);
                counts.push_back(1);
            } else {
                counts[(size_t)(it - kinds.begin())] += 1;
            }
        }
        std::vector<std::string> modal(20);
        for (int k = 0; k < 20; ++k) {
            int bestIdx = -1;
            int bestCnt = -1;
            for (size_t i = 0; i < kindsPerNode[(size_t)k].size(); ++i) {
                if (countsPerNode[(size_t)k][i] > bestCnt) {
                    bestCnt = countsPerNode[(size_t)k][i];
                    bestIdx = (int)i;
                }
            }
            if (bestIdx >= 0) modal[(size_t)k] = kindsPerNode[(size_t)k][(size_t)bestIdx];
        }
        for (int r = 0; r < 90; ++r) {
            if (recordings[(size_t)r].kind == modal[(size_t)bestNode[(size_t)r]]) purityNum += 1.0;
        }
    }
    double purity = purityNum / 90.0;

    // Write weights.csv
    {
        std::ofstream out("weights.csv");
        out << "node,step,a,b\n";
        out << std::setprecision(17);
        for (int k = 0; k < 20; ++k) {
            for (int i = 0; i < 48; ++i) {
                out << k << ',' << i << ',' << weights[(size_t)k][(size_t)i].a
                    << ',' << weights[(size_t)k][(size_t)i].b << '\n';
            }
        }
    }
    // Write nodes.csv
    {
        std::ofstream out("nodes.csv");
        out << "recording,node,distance\n";
        out << std::setprecision(17);
        for (int r = 0; r < 90; ++r) {
            out << r << ',' << bestNode[(size_t)r] << ',' << bestDist[(size_t)r] << '\n';
        }
    }
    // Write results.json
    {
        std::ofstream out("results.json");
        out << std::setprecision(17);
        out << "{\"qe\": " << qe << ", \"te\": " << te
            << ", \"nodes_used\": " << nodes_used << ", \"purity\": " << purity << "}\n";
    }
    return 0;
}
