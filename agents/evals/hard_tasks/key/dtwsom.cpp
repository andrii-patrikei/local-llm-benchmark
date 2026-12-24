// A self-organizing map of movements. The distance is dynamic time warping, and a node learns along the warping path.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

const int ROWS = 4, COLS = 5, NODES = ROWS * COLS, LENGTH = 48;
struct Point { double a, b; };
typedef std::vector<Point> Curve;

std::vector<int> numbers(const std::string& file) {
    std::ifstream in(file);
    std::string head;
    std::getline(in, head);
    std::vector<int> out;
    for (int v; in >> v;) out.push_back(v);
    return out;
}

struct Warp {                                             // the table of sums between a node and a recording
    int n = 0;
    std::vector<double> sum;
    double& at(int i, int j) { return sum[(size_t)(i * n + j)]; }
    double fill(const Curve& w, const Curve& x) {
        n = (int)x.size();
        sum.assign((size_t)(LENGTH * n), std::numeric_limits<double>::infinity());
        for (int i = 0; i < LENGTH; ++i)
            for (int j = 0; j < n; ++j) {
                if (5 * std::abs(i * (n - 1) - j * (LENGTH - 1)) > (LENGTH - 1) * (n - 1)) continue;
                const double da = w[(size_t)i].a - x[(size_t)j].a, db = w[(size_t)i].b - x[(size_t)j].b;
                double before = i || j ? std::numeric_limits<double>::infinity() : 0;
                if (i && j) before = std::min(before, at(i - 1, j - 1));
                if (i) before = std::min(before, at(i - 1, j));
                if (j) before = std::min(before, at(i, j - 1));
                at(i, j) = da * da + db * db + before;
            }
        return std::sqrt(at(LENGTH - 1, n - 1));
    }
    void learn(Curve& w, const Curve& x, double rate) {   // every point of the node goes towards the mean of the points that the path joins it with
        std::vector<Point> total(LENGTH, {0, 0});
        std::vector<int> many(LENGTH, 0);
        for (int i = LENGTH - 1, j = n - 1;;) {
            total[(size_t)i].a += x[(size_t)j].a;
            total[(size_t)i].b += x[(size_t)j].b;
            ++many[(size_t)i];
            if (!i && !j) break;
            const double inf = std::numeric_limits<double>::infinity();
            const double both = i && j ? at(i - 1, j - 1) : inf, up = i ? at(i - 1, j) : inf, left = j ? at(i, j - 1) : inf;
            if (both <= up && both <= left) { --i; --j; }
            else if (up <= left) --i;
            else --j;
        }
        for (size_t i = 0; i < LENGTH; ++i) {
            w[i].a += rate * (total[i].a / many[i] - w[i].a);
            w[i].b += rate * (total[i].b / many[i] - w[i].b);
        }
    }
};

int main() {
    std::vector<Curve> x;
    std::vector<std::string> kind;
    std::ifstream in("recordings.csv");
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream part(line);
        size_t r;
        int step;
        std::string name;
        Point p;
        part >> r >> name >> step >> p.a >> p.b;
        if (r == x.size()) { x.emplace_back(); kind.push_back(name); }
        x[r].push_back(p);
    }
    const std::vector<int> start = numbers("start.csv"), order = numbers("order.csv");
    std::vector<Curve> w(NODES, Curve(LENGTH));
    for (size_t k = 0; k < NODES; ++k) {
        const Curve& s = x[(size_t)start[k]];
        for (int i = 0; i < LENGTH; ++i) {
            const int top = i * ((int)s.size() - 1), low = top / (LENGTH - 1);
            const double rest = (double)(top % (LENGTH - 1)) / (LENGTH - 1);
            const Point p = s[(size_t)low], q = s[std::min((size_t)low + 1, s.size() - 1)];
            w[k][(size_t)i] = {p.a + rest * (q.a - p.a), p.b + rest * (q.b - p.b)};
        }
    }
    std::vector<Warp> warp(NODES);
    std::vector<double> d(NODES);
    const auto distances = [&](const Curve& c) {
#pragma omp parallel for schedule(static)
        for (int k = 0; k < NODES; ++k) d[(size_t)k] = warp[(size_t)k].fill(w[(size_t)k], c);
        return (int)(std::min_element(d.begin(), d.end()) - d.begin());
    };
    const int steps = (int)order.size();
    for (int t = 0; t < steps; ++t) {
        const Curve& c = x[(size_t)order[(size_t)t]];
        const int best = distances(c);
        const double part = (double)t / (steps - 1), alpha = 0.5 * std::pow(0.02 / 0.5, part), sigma = 2.5 * std::pow(0.4 / 2.5, part);
        for (int k = 0; k < NODES; ++k) {
            const int dr = k / COLS - best / COLS, dc = k % COLS - best % COLS;
            warp[(size_t)k].learn(w[(size_t)k], c, alpha * std::exp(-(dr * dr + dc * dc) / (2 * sigma * sigma)));
        }
    }
    std::ofstream weights("weights.csv"), nodes("nodes.csv");
    weights << std::setprecision(15) << "node,step,a,b\n";
    nodes << std::setprecision(15) << "recording,node,distance\n";
    for (size_t k = 0; k < NODES; ++k)
        for (size_t i = 0; i < LENGTH; ++i) weights << k << "," << i << "," << w[k][i].a << "," << w[k][i].b << "\n";
    double qe = 0;
    int apart = 0, most = 0, used = 0;
    std::vector<std::vector<std::string>> there(NODES);
    for (size_t r = 0; r < x.size(); ++r) {
        const int best = distances(x[r]);
        nodes << r << "," << best << "," << d[(size_t)best] << "\n";
        qe += d[(size_t)best];
        there[(size_t)best].push_back(kind[r]);
        d[(size_t)best] = std::numeric_limits<double>::infinity();
        const int second = (int)(std::min_element(d.begin(), d.end()) - d.begin());
        apart += std::abs(best / COLS - second / COLS) + std::abs(best % COLS - second % COLS) != 1;
    }
    for (const auto& names : there) {
        used += !names.empty();
        long largest = 0;
        for (const auto& name : names) largest = std::max(largest, (long)std::count(names.begin(), names.end(), name));
        most += (int)largest;
    }
    const double n = (double)x.size();
    std::ofstream("results.json") << std::setprecision(15) << "{\"qe\": " << qe / n << ", \"te\": " << apart / n << ", \"nodes_used\": " << used << ", \"purity\": " << most / n << "}\n";
}
