#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <vector>

int main() {
    std::ifstream in("signal.csv");
    if (!in) return 1;
    std::string header;
    if (!std::getline(in, header)) return 1;
    std::vector<int> s;
    s.reserve(20000);
    int v;
    while (in >> v) s.push_back(v);
    if (s.size() != 20000) return 1;

    const int N = 19950;
    std::vector<int> st0(N), st1(N), st2(N);
    for (int i = 0; i < N; ++i) {
        st0[i] = s[i];
        st1[i] = s[i + 25];
        st2[i] = s[i + 50];
    }

    std::vector<unsigned char> R(static_cast<std::size_t>(N) * N, 0);

    auto meets = [&](int i, int j) -> bool {
        int d0 = st0[i] - st0[j];
        if (d0 < 0) d0 = -d0;
        if (d0 > 1400) return false;
        int d1 = st1[i] - st1[j];
        if (d1 < 0) d1 = -d1;
        if (d1 > 1400) return false;
        int d2 = st2[i] - st2[j];
        if (d2 < 0) d2 = -d2;
        return d2 <= 1400;
    };

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        for (int j = i + 118; j < N; ++j) {
            if (meets(i, j)) {
                R[static_cast<std::size_t>(i) * N + j] = 1;
                R[static_cast<std::size_t>(j) * N + i] = 1;
            }
        }
    }

    long long ones = 0;
    for (unsigned char c : R) ones += c;

    long long denom_cells = 0;
    for (int d = 118; d < N; ++d) denom_cells += 2LL * (N - d);
    double rate = static_cast<double>(ones) / static_cast<double>(denom_cells);

    // Diagonal lines
    std::map<int, long long> diag_hist;
    long long diag_ones = 0;
    long long diag_lines = 0;
    long long diag_len_sum = 0;
    int diag_max = 0;
    for (int d = -(N - 1); d <= N - 1; ++d) {
        int i_start = (d > 0) ? 0 : -d;
        int i_end = (d > 0) ? (N - 1 - d) : (N - 1);
        int run = 0;
        for (int i = i_start; i <= i_end; ++i) {
            int j = i + d;
            if (R[static_cast<std::size_t>(i) * N + j]) {
                ++run;
            } else {
                if (run >= 20) {
                    ++diag_lines;
                    ++diag_hist[run];
                    diag_ones += run;
                    diag_len_sum += run;
                    if (run > diag_max) diag_max = run;
                }
                run = 0;
            }
        }
        if (run >= 20) {
            ++diag_lines;
            ++diag_hist[run];
            diag_ones += run;
            diag_len_sum += run;
            if (run > diag_max) diag_max = run;
        }
    }

    double determinism = static_cast<double>(diag_ones) / static_cast<double>(ones);
    double diagonal_mean = diag_lines ? static_cast<double>(diag_len_sum) / static_cast<double>(diag_lines) : 0.0;
    double entropy = 0.0;
    if (diag_lines > 0) {
        for (const auto &kv : diag_hist) {
            double p = static_cast<double>(kv.second) / static_cast<double>(diag_lines);
            entropy -= p * std::log(p);
        }
    }

    // Vertical lines
    std::map<int, long long> vert_hist;
    long long vert_ones = 0;
    long long vert_lines = 0;
    long long vert_len_sum = 0;
    int vert_max = 0;
    for (int j = 0; j < N; ++j) {
        int run = 0;
        for (int i = 0; i < N; ++i) {
            if (R[static_cast<std::size_t>(i) * N + j]) {
                ++run;
            } else {
                if (run >= 5) {
                    ++vert_lines;
                    ++vert_hist[run];
                    vert_ones += run;
                    vert_len_sum += run;
                    if (run > vert_max) vert_max = run;
                }
                run = 0;
            }
        }
        if (run >= 5) {
            ++vert_lines;
            ++vert_hist[run];
            vert_ones += run;
            vert_len_sum += run;
            if (run > vert_max) vert_max = run;
        }
    }
    double laminarity = static_cast<double>(vert_ones) / static_cast<double>(ones);
    double vertical_mean = vert_lines ? static_cast<double>(vert_len_sum) / static_cast<double>(vert_lines) : 0.0;

    // Adjacency lists
    std::vector<std::vector<int>> adj(N);
    for (int i = 0; i < N; ++i) {
        const unsigned char *row = &R[static_cast<std::size_t>(i) * N];
        for (int j = 0; j < N; ++j) {
            if (row[j]) adj[i].push_back(j);
        }
    }

    long long trans_num = 0;
    long long trans_den = 0;
    #pragma omp parallel
    {
        long long local_num = 0;
        long long local_den = 0;
        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            const std::vector<int> &nb = adj[i];
            long long deg = static_cast<long long>(nb.size());
            if (deg >= 2) {
                local_den += deg * (deg - 1);
                for (int a = 0; a < static_cast<int>(nb.size()); ++a) {
                    int j = nb[a];
                    const unsigned char *rowj = &R[static_cast<std::size_t>(j) * N];
                    for (int b = 0; b < static_cast<int>(nb.size()); ++b) {
                        if (b == a) continue;
                        int k = nb[b];
                        if (rowj[k]) ++local_num;
                    }
                }
            }
        }
        #pragma omp critical
        {
            trans_num += local_num;
            trans_den += local_den;
        }
    }
    double transitivity = trans_den ? static_cast<double>(trans_num) / static_cast<double>(trans_den) : 0.0;

    std::ofstream out("results.json");
    std::ostringstream ss;
    ss << std::setprecision(17);
    ss << "{\"ones\": " << ones
       << ", \"rate\": " << rate
       << ", \"determinism\": " << determinism
       << ", \"diagonal_mean\": " << diagonal_mean
       << ", \"diagonal_max\": " << diag_max
       << ", \"entropy\": " << entropy
       << ", \"laminarity\": " << laminarity
       << ", \"vertical_mean\": " << vertical_mean
       << ", \"vertical_max\": " << vert_max
       << ", \"transitivity\": " << transitivity << "}";
    out << ss.str() << "\n";
    return 0;
}
