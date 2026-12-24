// A batch map on a hexagonal grid without edges (a torus), then groups of nodes that touch each other (Ward).
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

const int ROWS = 10, COLS = 12, NODES = ROWS * COLS, DIM = 5, ROUNDS = 60, GROUPS = 6;
typedef std::array<double, DIM> Vec;

double squared(const Vec& a, const Vec& b) {
    double s = 0;
    for (size_t i = 0; i < DIM; ++i) s += (a[i] - b[i]) * (a[i] - b[i]);
    return s;
}

int main() {
    std::vector<Vec> x;
    std::ifstream in("states.csv"), first("start_nodes.csv");
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream part(line);
        Vec v;
        for (double& e : v) part >> e;
        x.push_back(v);
    }
    const double n = (double)x.size();
    for (size_t i = 0; i < DIM; ++i) {
        double mean = 0, var = 0;
        for (const Vec& v : x) mean += v[i] / n;
        for (const Vec& v : x) var += (v[i] - mean) * (v[i] - mean) / n;
        for (Vec& v : x) v[i] = (v[i] - mean) / std::sqrt(var);
    }
    std::vector<Vec> w;
    std::getline(first, line);
    for (size_t r; first >> r;) w.push_back(x[r]);

    const double height = std::sqrt(3.0) / 2;
    std::vector<std::vector<double>> far(NODES, std::vector<double>(NODES, 0));
    std::vector<std::vector<size_t>> near(NODES);
    for (int a = 0; a < NODES; ++a)
        for (int b = 0; b < NODES; ++b) {
            const double dx = a % COLS + 0.5 * (a / COLS % 2) - b % COLS - 0.5 * (b / COLS % 2), dy = (a / COLS - b / COLS) * height;
            double least = 1e9;
            for (int p = -1; p <= 1; ++p)
                for (int q = -1; q <= 1; ++q) least = std::min(least, std::hypot(dx + p * COLS, dy + q * ROWS * height));
            far[(size_t)a][(size_t)b] = least;
            if (std::abs(least - 1) < 1e-6) near[(size_t)a].push_back((size_t)b);
        }
    std::vector<size_t> best(x.size()), second(x.size());
    std::vector<double> error(x.size());
    const auto look = [&]() {
#pragma omp parallel for
        for (size_t i = 0; i < x.size(); ++i) {
            double d1 = std::numeric_limits<double>::infinity(), d2 = d1;
            for (size_t k = 0; k < NODES; ++k) {
                const double d = squared(x[i], w[k]);
                if (d < d1) { d2 = d1; second[i] = best[i]; d1 = d; best[i] = k; }
                else if (d < d2) { d2 = d; second[i] = k; }
            }
            error[i] = std::sqrt(d1);
        }
    };
    for (int t = 0; t < ROUNDS; ++t) {
        const double sigma = 4 * std::pow(0.5 / 4, (double)t / (ROUNDS - 1));
        look();
        for (size_t k = 0; k < NODES; ++k) {
            Vec sum = {};
            double total = 0;
            for (size_t i = 0; i < x.size(); ++i) {
                const double d = far[k][best[i]], h = std::exp(-d * d / (2 * sigma * sigma));
                total += h;
                for (size_t e = 0; e < DIM; ++e) sum[e] += h * x[i][e];
            }
            for (size_t e = 0; e < DIM; ++e) w[k][e] = sum[e] / total;
        }
    }
    look();

    std::vector<int> group(NODES);
    for (int k = 0; k < NODES; ++k) group[(size_t)k] = k;     // a group has the number of its smallest node
    std::vector<Vec> middle = w;
    std::vector<double> size(NODES, 1);
    double cost = 0;
    for (int left = NODES; left > GROUPS; --left) {
        cost = std::numeric_limits<double>::infinity();
        int a = 0, b = 0;
        for (size_t k = 0; k < NODES; ++k)
            for (size_t m : near[k]) {
                const int p = group[k], q = group[m];
                if (p >= q) continue;
                const double c = size[(size_t)p] * size[(size_t)q] / (size[(size_t)p] + size[(size_t)q]) * squared(middle[(size_t)p], middle[(size_t)q]);
                if (c < cost) { cost = c; a = p; b = q; }
            }
        for (size_t e = 0; e < DIM; ++e)
            middle[(size_t)a][e] = (size[(size_t)a] * middle[(size_t)a][e] + size[(size_t)b] * middle[(size_t)b][e]) / (size[(size_t)a] + size[(size_t)b]);
        size[(size_t)a] += size[(size_t)b];
        std::replace(group.begin(), group.end(), b, a);
    }
    std::vector<int> names = group;
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());

    std::ofstream nodes("nodes.csv"), rows("rows.csv");
    nodes << std::setprecision(15) << "node,w1,w2,w3,w4,w5,u,group\n";
    for (size_t k = 0; k < NODES; ++k) {
        double u = 0;
        for (size_t m : near[k]) u += std::sqrt(squared(w[k], w[m])) / (double)near[k].size();
        nodes << k;
        for (double e : w[k]) nodes << "," << e;
        nodes << "," << u << "," << std::find(names.begin(), names.end(), group[k]) - names.begin() << "\n";
    }
    rows << "row,node\n";
    double qe = 0, te = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        rows << i << "," << best[i] << "\n";
        qe += error[i] / n;
        te += std::find(near[best[i]].begin(), near[best[i]].end(), second[i]) == near[best[i]].end();
    }
    std::vector<size_t> used = best;
    std::sort(used.begin(), used.end());
    std::ofstream("results.json") << std::setprecision(15) << "{\"qe\": " << qe << ", \"te\": " << te / n << ", \"nodes_used\": " << std::unique(used.begin(), used.end()) - used.begin()
                                  << ", \"last_cost\": " << cost << "}\n";
}
