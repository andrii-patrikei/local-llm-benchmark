# The task

# The task that he got

Write a self-organizing map in C++ and prove that it is right.

Your files: som.cpp (the computation, in C++) and plot.py (the picture, Python with matplotlib).

Input files, already in your folder:
- iris.csv: 150 flowers, header "Sepal.Length","Sepal.Width","Petal.Length","Petal.Width","Species"
- start.csv: header flower, then 40 row numbers
- order.csv: header flower, then 10000 row numbers
The row numbers count the flowers from 0. They are fixed so that the result is the same in every language.

som.cpp does this, in double precision:
1. Z-score each of the 4 measurements: minus the mean, divided by the standard deviation (divide by n = 150, not by n - 1).
2. The map has 8 rows and 5 columns, 40 nodes. Node k (0 to 39) lies in row k div 5 and column k mod 5, both from 0. The start weights of node k are the z-scored values of flower start[k].
3. Train 10000 steps, t = 0 to 9999, each with ONE flower x, number order[t]:
   - the best node b has the smallest squared Euclidean distance to x (if two are equal, the lower number)
   - alpha = 0.5 * (0.01 / 0.5)^(t / 9999) and sigma = 3 * (0.5 / 3)^(t / 9999), so both decay exponentially
   - for every node k: w[k] = w[k] + alpha * exp(-d2 / (2 * sigma^2)) * (x - w[k]), where d2 = (row of k - row of b)^2 + (column of k - column of b)^2
4. Do the whole training twice, once with the simple version (plain loops) and once with the fast version, and compare the final weights.
5. With the final weights work out:
   - qe: the mean Euclidean distance from a flower to its best node (z-scored units)
   - te: the share of flowers whose best and second best node are not neighbours. Neighbours are nodes whose rows and whose columns differ by at most 1, so the diagonal counts
   - nodes_used: the number of nodes that are the best node of at least one flower
   - purity: the share of flowers that belong to the most frequent species of their node. If two species are equally frequent, only one of them counts
6. Write these files:
   - weights.csv: header node,row,col,w1,w2,w3,w4, then node 0 to 39, at least 12 significant digits
   - nodes.csv: header flower,node, then flower 0 to 149, each with its best node
   - results.json: {"qe": ..., "te": ..., "nodes_used": ..., "purity": ..., "max_diff": ...}, where max_diff is the largest absolute difference between the final weights of the two versions

plot.py reads these files and iris.csv and writes map.png, 800 to 1200 pixels wide, with three panels:
- U-matrix: the mean distance from the weights of each node (all 4) to those of its direct neighbours (up, down, left, right), with a colour bar
- the 150 flowers on the map, each at its node, spread a little within the cell so that none hides another. Every species has its own colour AND its own marker, with a legend outside the data
- one component plane: the weights of petal length, with a colour bar
All three panels have the same orientation and the same row and column numbers on the axes.

C++: only the standard library and OpenMP. The compiler must not print any warning.

The test puts only som.cpp and plot.py into an empty folder with the three input files and runs exactly this:
  g++ -O2 -std=c++17 -Wall -Wextra -fopenmp som.cpp -o som
  ./som
  python3 plot.py


# The files that he has handed in

## som.cpp

````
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
````

## plot.py

````
"""Draws the trained self-organizing map: U-matrix, flower assignment, one component plane."""
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROWS, COLS = 8, 5
OUT = "map.png"

# ---------- read the files produced by som ----------
weights = []
with open("weights.csv") as fh:
    rows = list(csv.reader(fh))
    assert rows[0] == ["node", "row", "col", "w1", "w2", "w3", "w4"], rows[0]
    for r in rows[1:]:
        weights.append((int(r[0]), int(r[1]), int(r[2]),
                        [float(r[3]), float(r[4]), float(r[5]), float(r[6])]))
assert len(weights) == 40
assert [w[0] for w in weights] == list(range(40))
assert all(w[1] == w[0] // COLS and w[2] == w[0] % COLS for w in weights)
W = np.array([w[3] for w in weights], dtype=float)          # shape (40, 4)

flowers_of_node = [[] for _ in range(ROWS * COLS)]
with open("nodes.csv") as fh:
    rows = list(csv.reader(fh))
    assert rows[0] == ["flower", "node"], rows[0]
    for r in rows[1:]:
        flowers_of_node[int(r[1])].append(int(r[0]))

species = []
with open("iris.csv") as fh:
    rows = list(csv.reader(fh))
    assert rows[0] == ["Sepal.Length", "Sepal.Width", "Petal.Length", "Petal.Width", "Species"]
    for r in rows[1:]:
        species.append(r[4])
assert len(species) == 150

# ---------- U-matrix: mean distance to the direct neighbours ----------
def neighbours(k):
    r, c = k // COLS, k % COLS
    out = []
    for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
        if 0 <= rr < ROWS and 0 <= cc < COLS:
            out.append(rr * COLS + cc)
    return out

um = np.zeros((ROWS, COLS))
for k in range(ROWS * COLS):
    nb = neighbours(k)
    dists = [float(np.linalg.norm(W[k] - W[j])) for j in nb]
    um[k // COLS, k % COLS] = sum(dists) / len(dists)

# ---------- component plane: petal length = w3 ----------
petal = np.array([W[k][2] for k in range(ROWS * COLS)]).reshape(ROWS, COLS)

# ---------- scatter positions: spread inside the cell, deterministically ----------
xs = np.zeros(150)
ys = np.zeros(150)
for k in range(ROWS * COLS):
    members = sorted(flowers_of_node[k])
    g = max(1, int(math.ceil(math.sqrt(len(members))))) if members else 1
    step = 0.75 / g
    for i, fl in enumerate(members):
        gi, gj = divmod(i, g)
        xs[fl] = (k % COLS) + (gj - (g - 1) / 2.0) * step
        ys[fl] = (k // COLS) + (gi - (g - 1) / 2.0) * step

# ---------- drawing ----------
seen = []
for s in species:
    if s not in seen:
        seen.append(s)
colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]
markers = ["o", "s", "^", "D", "v"]

fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.6))
fig.subplots_adjust(left=0.06, right=0.88, top=0.86, bottom=0.20, wspace=0.35)


def style(ax, title):
    ax.set_xlim(-0.5, COLS - 0.5)
    ax.set_ylim(ROWS - 0.5, -0.5)          # row 0 on top, as in imshow
    ax.set_xticks(np.arange(COLS))
    ax.set_yticks(np.arange(ROWS))
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_title(title)


im0 = axes[0].imshow(um, origin="upper", cmap="viridis", aspect="equal")
style(axes[0], "U-matrix")
cb0 = fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.03)
cb0.set_label("mean distance to neighbours")

for sp_i, sp in enumerate(seen):
    idx = [i for i in range(150) if species[i] == sp]
    axes[1].scatter(xs[idx], ys[idx], s=42, c=colors[sp_i % len(colors)],
                    marker=markers[sp_i % len(markers)], edgecolors="black",
                    linewidths=0.4, label=sp, zorder=3)
for k in range(ROWS * COLS):
    axes[1].add_patch(plt.Rectangle((k % COLS - 0.5, k // COLS - 0.5), 1, 1,
                                    fill=False, edgecolor="0.75", linewidth=0.6))
style(axes[1], "flowers on the map (150)")

im2 = axes[2].imshow(petal, origin="upper", cmap="coolwarm", aspect="equal")
style(axes[2], "component plane: petal length (w3)")
cb2 = fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.03)
cb2.set_label("petal length weight (z-score)")

handles = [Line2D([0], [0], marker=markers[i % len(markers)], color="w",
                  markerfacecolor=colors[i % len(colors)], markeredgecolor="black",
                  markersize=8, label=sp) for i, sp in enumerate(seen)]
fig.legend(handles=handles, loc="lower center", ncol=len(seen),
           bbox_to_anchor=(0.5, 0.0), frameon=True, title="species")

fig.suptitle("Self-organizing map of the iris data (8 x 5 nodes)", fontsize=13)

try:
    from llm_tools import check_figure
except ImportError:  # not available -> just draw
    def check_figure(fig):
        pass
check_figure(fig)
fig.savefig(OUT, dpi=100)
print("wrote", OUT)
````

# The work

_Turn 1: 155 tokens, 5.81 s, context 8370_

## run ls; head -3 iris.csv start.csv order.csv; wc -l iris.csv start.csv order.csv

```
exit code: 0   time: 0.01 s
--- stdout ---
iris.csv
order.csv
plot.py
som.cpp
start.csv
==> iris.csv <==
"Sepal.Length","Sepal.Width","Petal.Length","Petal.Width","Species"
5.1,3.5,1.4,0.2,"setosa"
4.9,3,1.4,0.2,"setosa"

==> start.csv <==
flower
44
125

==> order.csv <==
flower
149
81
  151 iris.csv
   41 start.csv
10001 order.csv
10193 total

```

## run g++ -O2 -std=c++17 -Wall -Wextra -fopenmp som.cpp -o som 2>warnings.txt; echo "exit=$?"; cat warnings.txt

```
exit code: 0   time: 0.62 s   largest memory: 134 MB
--- stdout ---
exit=0

```

_Turn 2: 1217 tokens, 15.27 s, context 9792_

Compiles without warnings. Now run it and write an independent Python reference implementation.

## run ./som && head -3 weights.csv && cat results.json && head -3 nodes.csv

```
exit code: 0   time: 0.04 s
--- stdout ---
threads=4
qe=0.370695911462 te=0.00666666666667 nodes_used=35 purity=0.966666666667 max_diff=0
node,row,col,w1,w2,w3,w4
0,0,0,-0.5473056018643,2.07119766305294,-1.29093472293363,-1.21057322742448
1,0,1,-0.887868710105696,1.36331474971401,-1.30269956348137,-1.22918149630244
{"qe": 0.370695911461743, "te": 0.00666666666666667, "nodes_used": 35, "purity": 0.966666666666667, "max_diff": 0}
flower,node
0,6
1,4

```

## write_file ref.py

text:
````
import csv, json, math
import numpy as np

rows = list(csv.reader(open("iris.csv")))
assert rows[0] == ["Sepal.Length","Sepal.Width","Petal.Length","Petal.Width","Species"]
data = np.array([[float(v) for v in r[:4]] for r in rows[1:]])
species = [r[4].strip('"') for r in rows[1:]]
assert data.shape == (150,4)

mu = data.mean(axis=0)
sd = data.std(axis=0)  # population, divisor n
z = (data - mu) / sd

start = [int(r[0]) for r in list(csv.reader(open("start.csv")))[1:]]
order = [int(r[0]) for r in list(csv.reader(open("order.csv")))[1:]]
assert len(start) == 40 and len(order) == 10000

w = np.array([z[s] for s in start], dtype=float)  # (40,4)
ROWS, COLS = 8, 5
T = 10000
for t in range(T):
    x = z[order[t]]
    d2 = ((w - x)**2).sum(axis=1)
    b = int(np.argmin(d2))  # argmin returns first minimum -> lowest index on ties
    alpha = 0.5 * (0.01/0.5)**(t/(T-1))
    sigma = 3.0 * (0.5/3.0)**(t/(T-1))
    r, c = divmod(b, COLS)
    kr = np.arange(40)//COLS; kc = np.arange(40)%COLS
    dd = (kr-r)**2 + (kc-c)**2
    coef = alpha*np.exp(-dd/(2*sigma**2))
    w = w + coef[:,None]*(x - w)

# quality
d2 = ((z[:,None,:]-w[None,:,:])**2).sum(axis=2)  # (150,40)
# sort by (d2, node)
ordv = np.argsort(d2, axis=1, kind="stable")
b1 = ordv[:,0]; b2 = ordv[:,1]
qe = np.sqrt(d2[np.arange(150), b1]).mean()
dr = np.abs(b1//COLS - b2//COLS); dc = np.abs(b1%COLS - b2%COLS)
te = float(np.mean(~((dr<=1)&(dc<=1))))
nodes_used = len(set(b1.tolist()))
pure = 0
for i in range(150):
    sp = [sum(1 for j in range(150) if b1[j]==b1[i] and species[j]==s) for s in set(species)]
    # simpler: count species of flowers assigned to node b1[i]
    members = [species[j] for j in range(150) if b1[j]==b1[i]]
    cnt = max(members.count(s) for s in set(members))
    if members.count(species[i]) == cnt: pure += 1
purity = pure/150

res = json.load(open("results.json"))
print("qe  ref=%.12f got=%s" % (qe, res["qe"]))
print("te  ref=%.12f got=%s" % (te, res["te"]))
print("nodes_used ref=%d got=%s" % (nodes_used, res["nodes_used"]))
print("purity ref=%.12f got=%s" % (purity, res["purity"]))

# compare weights.csv
wl = list(csv.reader(open("weights.csv")))[1:]
maxw = max(abs(float(r[3+j]) - w[k,j]) for k in range(40) for j in range(4) for r in [wl[k]])
print("max weight diff vs ref:", maxw)
# nodes.csv
nl = list(csv.reader(open("nodes.csv")))[1:]
bad = sum(1 for i,r in enumerate(nl) if int(r[1]) != b1[i])
print("nodes.csv mismatches:", bad)

````

```
ref.py: 64 lines written.
```

_Turn 3: 178 tokens, 2.5 s, context 10334_

## run python3 ref.py

```
exit code: 0   time: 0.16 s   largest memory: 20 MB
--- stdout ---
qe  ref=0.370695911462 got=0.370695911461743
te  ref=0.006666666667 got=0.00666666666666667
nodes_used ref=35 got=35
purity ref=0.966666666667 got=0.966666666666667
max weight diff vs ref: 4.884981308350689e-15
nodes.csv mismatches: 0

```

_Turn 4: 530 tokens, 7.47 s, context 11065_

All numbers match my independent reference. Now run plot.py and view the figure.

## run python3 plot.py && python3 -c "from PIL import Image; im=Image.open('map.png'); print(im.size)"

```
exit code: 0   time: 0.68 s   largest memory: 63 MB
--- stdout ---
check_figure: OK
wrote map.png
(1150, 460)

```

_Turn 5: 27 tokens, 0.47 s, context 11151_

## view_image map.png

```
You see it in the next message.
```

_Turn 6: 839 tokens, 12.84 s, context 12523_

Everything checks out:

**Verification of som.cpp against the task, word by word:**
1. Z-score using the mean and population standard deviation (divisor n=150) — my independent numpy reference agrees to 5e-15 on the weights.
2. 8×5 grid, node k at (k div 5, k mod 5), initial weights = z-scored start[k] — confirmed by the weights.csv match.
3. Training: BMU with lowest-number tiebreak, alpha = 0.5·(0.01/0.5)^(t/9999), sigma = 3·(0.5/3)^(t/9999), update w += α·exp(−d²_grid/(2σ²))·(x−w), with d²_grid being the squared grid distance — matches the reference exactly (max weight diff 4.9e-15).
4. Two versions (plain + OpenMP) run and compared; max_diff = 0.
5. Metrics independently reproduced: qe = 0.370695911462, te = 0.006667 (neighbors including diagonal, dr≤1 and dc≤1), nodes_used = 35, purity = 0.966667 — all match results.json exactly; nodes.csv matches the reference BMUs on all 150 flowers.
6. Output files: weights.csv with correct header, 40 rows, 15 significant digits; nodes.csv correct; results.json has all five keys including max_diff.

**Compile:** `g++ -O2 -std=c++17 -Wall -Wextra -fopenmp` produced zero warnings.

**plot.py / map.png:** 1150 px wide (within 800–1200). Three panels, all with row 0 on top, rows 0–7 and columns 0–4 on the axes (same orientation and numbering). U-matrix = mean Euclidean distance to up/down/left/right neighbours, with colour bar. All 150 flowers plotted at their nodes, spread within cells, each species a distinct colour and marker, legend below/outside the data. Component plane shows w3 = Petal.Length with a colour bar, and the setosa/versicolor/virginica bands in it are consistent with the scatter panel (setosa top with low petal weights, virginica bottom).

## finish right none

```
Done.
```

