// The land is worked out in bands of rows. Then every run of land in a row is joined with the runs above it that it touches (union-find),
// so only the runs stay in memory, never the whole picture.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <numeric>
#include <tuple>
#include <vector>

const int COLS = 20480, ROWS = 20481, STEPS = 1000, BAND = 128;
struct Run { int from, to, id; };
struct Island { long long size; int left, right, top, bottom; };

int count(double x, double y) {
    const double q = (x - 0.25) * (x - 0.25) + y * y;
    if (q * (q + x - 0.25) < 0.2499 * y * y || (x + 1) * (x + 1) + y * y < 0.0624) return 0;       // surely inside the two largest parts
    double re = 0, im = 0;
    for (int n = 1; n <= STEPS; ++n) {
        const double t = re * re - im * im + x;
        im = 2 * re * im + y;
        re = t;
        if (re * re + im * im > 4) return n;
    }
    return 0;
}
std::vector<int> parent;
int root(int a) {
    while (parent[(size_t)a] != a) a = parent[(size_t)a] = parent[(size_t)parent[(size_t)a]];
    return a;
}

int main() {
    std::vector<uint8_t> land((size_t)BAND * COLS);
    std::vector<Island> all;
    std::vector<Run> above, now;
    long long points = 0, total = 0;
    for (int first = 0; first < ROWS; first += BAND) {
        const int rows = std::min(BAND, ROWS - first);
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : points, total)
        for (int r = 0; r < rows; ++r)
            for (int j = 0; j < COLS; ++j) {
                const int n = count(-2 + j / 8192.0, (10240 - (first + r)) / 8192.0);
                land[(size_t)r * COLS + (size_t)j] = n == 0;
                points += n == 0;
                total += n;
            }
        for (int r = 0; r < rows; ++r) {
            now.clear();
            const uint8_t* row = &land[(size_t)r * COLS];
            for (int j = 0; j < COLS; ++j) {
                if (!row[j]) continue;
                const int from = j;
                while (j + 1 < COLS && row[j + 1]) ++j;
                now.push_back({from, j, (int)parent.size()});
                parent.push_back((int)parent.size());
                all.push_back({j - from + 1, from, j, first + r, first + r});
            }
            size_t a = 0;
            for (const Run& run : now) {
                while (a < above.size() && above[a].to < run.from) ++a;
                for (size_t b = a; b < above.size() && above[b].from <= run.to; ++b) {
                    const int p = root(above[b].id), q = root(run.id);
                    if (p != q) parent[(size_t)std::max(p, q)] = std::min(p, q);
                }
            }
            std::swap(above, now);
        }
    }
    std::vector<Island> islands;
    for (size_t i = 0; i < all.size(); ++i) {
        const size_t p = (size_t)root((int)i);
        if (p == i) continue;
        Island& a = all[p];
        const Island& b = all[i];
        a = {a.size + b.size, std::min(a.left, b.left), std::max(a.right, b.right), std::min(a.top, b.top), std::max(a.bottom, b.bottom)};
    }
    for (size_t i = 0; i < all.size(); ++i)
        if (parent[i] == (int)i) islands.push_back(all[i]);
    std::sort(islands.begin(), islands.end(), [](const Island& a, const Island& b) { return std::tie(b.size, a.top, a.left) < std::tie(a.size, b.top, b.left); });
    std::ofstream out("islands.csv");
    out << "size,left,right,top,bottom\n";
    for (size_t i = 0; i < std::min<size_t>(200, islands.size()); ++i)
        out << islands[i].size << "," << islands[i].left << "," << islands[i].right << "," << islands[i].top << "," << islands[i].bottom << "\n";
    const long long single = std::count_if(islands.begin(), islands.end(), [](const Island& a) { return a.size == 1; });
    std::ofstream("results.json") << "{\"land\": " << points << ", \"islands\": " << islands.size() << ", \"single\": " << single << ", \"total\": " << total << "}\n";
}
