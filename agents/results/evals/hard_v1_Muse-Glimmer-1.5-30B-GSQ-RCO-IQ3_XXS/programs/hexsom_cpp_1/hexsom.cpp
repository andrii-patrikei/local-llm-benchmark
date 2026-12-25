#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

int main() {
    const int NROWS = 1500;
    const int DIM = 5;
    const int C = 12;
    const int NODES = 120;
    const int ROUNDS = 60;
    const int GROUPS_FINAL = 6;

    // Read states.csv
    std::vector<std::vector<double>> raw(NROWS, std::vector<double>(DIM));
    {
        std::ifstream in("states.csv");
        if (!in) return 1;
        std::string header;
        if (!std::getline(in, header)) return 1;
        for (int i = 0; i < NROWS; ++i) {
            std::string line;
            if (!std::getline(in, line)) return 1;
            int j = 0;
            std::size_t pos = 0;
            while (j < DIM) {
                std::size_t comma = line.find(',', pos);
                std::string tok = (comma == std::string::npos)
                    ? line.substr(pos) : line.substr(pos, comma - pos);
                raw[i][j] = std::stod(tok);
                ++j;
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
            if (j != DIM) return 1;
        }
    }
    // Z-score
    std::vector<double> mean(DIM, 0.0);
    for (int i = 0; i < NROWS; ++i)
        for (int j = 0; j < DIM; ++j) mean[j] += raw[i][j];
    for (int j = 0; j < DIM; ++j) mean[j] /= NROWS;
    std::vector<double> sd(DIM, 0.0);
    for (int i = 0; i < NROWS; ++i)
        for (int j = 0; j < DIM; ++j) {
            double d = raw[i][j] - mean[j];
            sd[j] += d * d;
        }
    for (int j = 0; j < DIM; ++j) sd[j] = std::sqrt(sd[j] / NROWS);
    std::vector<std::vector<double>> x(NROWS, std::vector<double>(DIM));
    for (int i = 0; i < NROWS; ++i)
        for (int j = 0; j < DIM; ++j) x[i][j] = (raw[i][j] - mean[j]) / sd[j];

    // Read start_nodes.csv
    std::vector<int> start(NODES);
    {
        std::ifstream in("start_nodes.csv");
        if (!in) return 1;
        std::string header;
        if (!std::getline(in, header)) return 1;
        for (int k = 0; k < NODES; ++k) {
            std::string tok;
            if (!std::getline(in, tok)) return 1;
            start[k] = std::stoi(tok);
        }
    }

    // Node positions
    const double SQRT3 = std::sqrt(3.0);
    std::vector<double> px(NODES), py(NODES);
    for (int k = 0; k < NODES; ++k) {
        int r = k / C;
        int c = k % C;
        px[k] = c + 0.5 * (r % 2);
        py[k] = r * SQRT3 / 2.0;
    }
    const double PERIOD_X = 12.0;
    const double PERIOD_Y = 10.0 * SQRT3 / 2.0;

    auto grid_dist = [&](int a, int b) -> double {
        double best = std::numeric_limits<double>::infinity();
        for (int ix = -2; ix <= 2; ++ix) {
            for (int iy = -2; iy <= 2; ++iy) {
                double dx = (px[b] + ix * PERIOD_X) - px[a];
                double dy = (py[b] + iy * PERIOD_Y) - py[a];
                double d = std::sqrt(dx * dx + dy * dy);
                if (d < best) best = d;
            }
        }
        return best;
    };

    // Precompute distances and neighbours
    std::vector<std::vector<double>> dist(NODES, std::vector<double>(NODES));
    std::vector<std::vector<int>> neighbours(NODES);
    for (int a = 0; a < NODES; ++a) {
        for (int b = 0; b < NODES; ++b) {
            dist[a][b] = grid_dist(a, b);
            if (a != b && std::fabs(dist[a][b] - 1.0) < 1e-9) neighbours[a].push_back(b);
        }
    }

    auto euclid = [&](const std::vector<double>& a, const std::vector<double>& b) -> double {
        double s = 0.0;
        for (int j = 0; j < DIM; ++j) {
            double d = a[j] - b[j];
            s += d * d;
        }
        return std::sqrt(s);
    };

    // Initial weights
    std::vector<std::vector<double>> w(NODES, std::vector<double>(DIM));
    for (int k = 0; k < NODES; ++k) w[k] = x[start[k]];

    // Training
    std::vector<int> bmu(NROWS);
    for (int t = 0; t < ROUNDS; ++t) {
        double sigma = 4.0 * std::pow(0.5 / 4.0, (double)t / 59.0);
        // BMU per row
        for (int i = 0; i < NROWS; ++i) {
            int best = 0;
            double bestd = euclid(x[i], w[0]);
            for (int k = 1; k < NODES; ++k) {
                double d = euclid(x[i], w[k]);
                if (d < bestd) {
                    bestd = d;
                    best = k;
                }
            }
            bmu[i] = best;
        }
        std::vector<std::vector<double>> nw(NODES, std::vector<double>(DIM, 0.0));
        std::vector<double> denom(NODES, 0.0);
        for (int k = 0; k < NODES; ++k) {
            for (int i = 0; i < NROWS; ++i) {
                double d = dist[k][bmu[i]];
                double h = std::exp(-(d * d) / (2.0 * sigma * sigma));
                denom[k] += h;
                for (int j = 0; j < DIM; ++j) nw[k][j] += h * x[i][j];
            }
            for (int j = 0; j < DIM; ++j) nw[k][j] /= denom[k];
        }
        w = nw;
    }

    // Final BMU and second BMU
    std::vector<int> best(NROWS), second(NROWS);
    double qe_sum = 0.0;
    int topo_errors = 0;
    std::vector<int> used(NODES, 0);
    for (int i = 0; i < NROWS; ++i) {
        int b1 = -1, b2 = -1;
        double d1 = std::numeric_limits<double>::infinity();
        double d2 = std::numeric_limits<double>::infinity();
        for (int k = 0; k < NODES; ++k) {
            double d = euclid(x[i], w[k]);
            if (d < d1) {
                d2 = d1; b2 = b1;
                d1 = d; b1 = k;
            } else if (d < d2) {
                d2 = d; b2 = k;
            }
        }
        best[i] = b1;
        second[i] = b2;
        qe_sum += d1;
        used[b1] = 1;
        bool is_neigh = false;
        for (int nb : neighbours[b1]) if (nb == b2) is_neigh = true;
        if (!is_neigh) ++topo_errors;
    }
    double qe = qe_sum / NROWS;
    double te = (double)topo_errors / NROWS;
    int nodes_used = 0;
    for (int v : used) if (v) ++nodes_used;

    // u per node
    std::vector<double> u(NODES, 0.0);
    for (int k = 0; k < NODES; ++k) {
        double s = 0.0;
        for (int nb : neighbours[k]) s += euclid(w[k], w[nb]);
        u[k] = s / (double)neighbours[k].size();
    }

    // Clustering
    // Each group: sorted vector of node ids
    std::vector<std::vector<int>> groups;
    for (int k = 0; k < NODES; ++k) groups.push_back({k});
    double last_cost = 0.0;

    auto group_mean = [&](const std::vector<int>& g) -> std::vector<double> {
        std::vector<double> m(DIM, 0.0);
        for (int node : g) for (int j = 0; j < DIM; ++j) m[j] += w[node][j];
        for (int j = 0; j < DIM; ++j) m[j] /= (double)g.size();
        return m;
    };
    auto touches = [&](const std::vector<int>& a, const std::vector<int>& b) -> bool {
        // Use neighbour sets via bool array
        std::vector<char> inb(NODES, 0);
        for (int node : b) inb[node] = 1;
        for (int node : a) {
            for (int nb : neighbours[node]) if (inb[nb]) return true;
        }
        return false;
    };

    while ((int)groups.size() > GROUPS_FINAL) {
        int best_i = -1, best_j = -1;
        double best_cost = std::numeric_limits<double>::infinity();
        int G = (int)groups.size();
        for (int i = 0; i < G; ++i) {
            for (int j = i + 1; j < G; ++j) {
                if (!touches(groups[i], groups[j])) continue;
                double A = (double)groups[i].size();
                double B = (double)groups[j].size();
                std::vector<double> ma = group_mean(groups[i]);
                std::vector<double> mb = group_mean(groups[j]);
                double sq = 0.0;
                for (int d = 0; d < DIM; ++d) {
                    double diff = ma[d] - mb[d];
                    sq += diff * diff;
                }
                double cost = A * B / (A + B) * sq;
                if (cost < best_cost) {
                    best_cost = cost;
                    best_i = i;
                    best_j = j;
                }
            }
        }
        // Merge best_j into best_i
        groups[best_i].insert(groups[best_i].end(), groups[best_j].begin(), groups[best_j].end());
        std::sort(groups[best_i].begin(), groups[best_i].end());
        groups.erase(groups.begin() + best_j);
        last_cost = best_cost;
    }

    // Number groups by smallest node
    std::vector<std::vector<int>> ordered = groups;
    std::sort(ordered.begin(), ordered.end(),
              [](const std::vector<int>& a, const std::vector<int>& b) {
                  return a.front() < b.front();
              });
    std::vector<int> node_group(NODES, -1);
    for (int gi = 0; gi < (int)ordered.size(); ++gi)
        for (int node : ordered[gi]) node_group[node] = gi;

    // Write nodes.csv
    {
        std::ofstream out("nodes.csv");
        out << "node,w1,w2,w3,w4,w5,u,group\n";
        out << std::setprecision(17) << std::fixed;
        // fixed with 17 decimals gives >=12 sig digits; but integers would be long.
        // Use fixed 15? Use setprecision(17) fixed is fine.
        for (int k = 0; k < NODES; ++k) {
            out << k << ','
                << std::setprecision(17) << std::fixed << w[k][0] << ','
                << std::setprecision(17) << std::fixed << w[k][1] << ','
                << std::setprecision(17) << std::fixed << w[k][2] << ','
                << std::setprecision(17) << std::fixed << w[k][3] << ','
                << std::setprecision(17) << std::fixed << w[k][4] << ','
                << std::setprecision(17) << std::fixed << u[k] << ','
                << node_group[k] << '\n';
        }
    }
    {
        std::ofstream out("rows.csv");
        out << "row,node\n";
        for (int i = 0; i < NROWS; ++i) out << i << ',' << best[i] << '\n';
    }
    {
        std::ofstream out("results.json");
        out << std::setprecision(17) << std::fixed;
        out << "{\"qe\": " << qe << ", \"te\": " << te
            << ", \"nodes_used\": " << nodes_used
            << ", \"last_cost\": " << last_cost << "}\n";
    }
    return 0;
}
