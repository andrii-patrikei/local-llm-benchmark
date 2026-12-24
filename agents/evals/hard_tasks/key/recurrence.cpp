// The table as bits, 50 MB. It is symmetric, so a row is also a column.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

const int DELAY = 25, LIMIT = 1400, APART = 118, DIAGONAL = 20, VERTICAL = 5;

struct Lines {                                            // how many lines there are of every length
    std::vector<long long> number;
    explicit Lines(int n) : number((size_t)n + 1, 0) {}
    void add(int length) { if (length) ++number[(size_t)length]; }
    void add(const Lines& o) { for (size_t i = 0; i < number.size(); ++i) number[i] += o.number[i]; }
    double sum(int shortest, bool points) const {
        double s = 0;
        for (size_t l = (size_t)shortest; l < number.size(); ++l) s += (double)number[l] * (points ? (double)l : 1.0);
        return s;
    }
    int longest() const { size_t l = number.size() - 1; while (l && !number[l]) --l; return (int)l; }
};

int main() {
    std::ifstream in("signal.csv");
    std::string head;
    std::getline(in, head);
    std::vector<int> s;
    for (int v; in >> v;) s.push_back(v);
    const int n = (int)s.size() - 2 * DELAY;
    const size_t words = (size_t)(n + 63) / 64;
    std::vector<uint64_t> table((size_t)n * words, 0);
    const auto meet = [&](int i, int j) {
        return std::abs(i - j) >= APART && std::abs(s[(size_t)i] - s[(size_t)j]) <= LIMIT && std::abs(s[(size_t)(i + DELAY)] - s[(size_t)(j + DELAY)]) <= LIMIT
            && std::abs(s[(size_t)(i + 2 * DELAY)] - s[(size_t)(j + 2 * DELAY)]) <= LIMIT;
    };
    Lines diagonal(n), vertical(n);
    long long ones = 0, triples = 0, closed = 0;
#pragma omp parallel
    {
        Lines d(n), v(n);
#pragma omp for schedule(dynamic, 32) reduction(+ : ones, triples)
        for (int i = 0; i < n; ++i) {
            long long here = 0;
            int run = 0;
            for (int j = 0; j < n; ++j) {
                if (meet(i, j)) { table[(size_t)i * words + (size_t)j / 64] |= 1ULL << (j % 64); ++here; ++run; }
                else { v.add(run); run = 0; }
            }
            v.add(run);
            ones += here;
            triples += here * (here - 1);
        }
#pragma omp for schedule(dynamic, 32)
        for (int lag = APART; lag < n; ++lag) {           // the lower half has the same lines again
            int run = 0;
            for (int i = 0; i + lag < n; ++i) {
                if (meet(i, i + lag)) ++run;
                else { d.add(run); run = 0; }
            }
            d.add(run);
        }
#pragma omp for schedule(dynamic, 32) reduction(+ : closed)
        for (int i = 0; i < n; ++i) {
            const uint64_t* a = &table[(size_t)i * words];
            for (int j = 0; j < n; ++j) {
                if (!(a[j / 64] >> (j % 64) & 1)) continue;
                const uint64_t* b = &table[(size_t)j * words];
                for (size_t w = 0; w < words; ++w) closed += __builtin_popcountll(a[w] & b[w]);
            }
        }
#pragma omp critical
        { diagonal.add(d); vertical.add(v); }
    }
    double pairs = (double)n * n - n, entropy = 0;
    for (int k = 1; k < APART; ++k) pairs -= 2.0 * (n - k);
    const double lines = diagonal.sum(DIAGONAL, false);
    for (size_t l = DIAGONAL; l < diagonal.number.size(); ++l)
        if (diagonal.number[l]) { const double p = (double)diagonal.number[l] / lines; entropy -= p * std::log(p); }
    std::ofstream out("results.json");
    out << std::setprecision(15) << "{\"ones\": " << ones << ", \"rate\": " << (double)ones / pairs << ", \"determinism\": " << 2 * diagonal.sum(DIAGONAL, true) / (double)ones
        << ", \"diagonal_mean\": " << diagonal.sum(DIAGONAL, true) / lines << ", \"diagonal_max\": " << diagonal.longest() << ", \"entropy\": " << entropy
        << ", \"laminarity\": " << vertical.sum(VERTICAL, true) / (double)ones << ", \"vertical_mean\": " << vertical.sum(VERTICAL, true) / vertical.sum(VERTICAL, false)
        << ", \"vertical_max\": " << vertical.longest() << ", \"transitivity\": " << (double)closed / (double)triples << "}\n";
}
