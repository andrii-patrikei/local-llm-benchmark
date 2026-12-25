#include <omp.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main() {
    const int M = 20000;
    const int N = 19950;
    const int LAG = 25;
    const int THRESH = 1400;
    const int MIN_SEP = 118;
    const int DIAG_MIN = 20;
    const int VERT_MIN = 5;

    std::vector<int> s(M);
    {
        std::ifstream in("signal.csv");
        if (!in) {
            return 1;
        }
        std::string header;
        if (!(in >> header)) {
            return 1;
        }
        for (int i = 0; i < M; ++i) {
            if (!(in >> s[i])) {
                return 1;
            }
        }
    }

    std::vector<unsigned char> R(static_cast<std::size_t>(N) * static_cast<std::size_t>(N), 0);

    long long ones = 0;
    #pragma omp parallel reduction(+:ones)
    {
        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            int a0 = s[i];
            int a1 = s[i + LAG];
            int a2 = s[i + 2 * LAG];
            std::size_t base = static_cast<std::size_t>(i) * static_cast<std::size_t>(N);
            for (int j = 0; j < N; ++j) {
                int diff = i - j;
                if (diff < 0) diff = -diff;
                if (diff < MIN_SEP) continue;
                int d0 = a0 - s[j];
                if (d0 < 0) d0 = -d0;
                if (d0 > THRESH) continue;
                int d1 = a1 - s[j + LAG];
                if (d1 < 0) d1 = -d1;
                if (d1 > THRESH) continue;
                int d2 = a2 - s[j + 2 * LAG];
                if (d2 < 0) d2 = -d2;
                if (d2 > THRESH) continue;
                R[base + static_cast<std::size_t>(j)] = 1;
                ++ones;
            }
        }
    }

    long long eligible = 0;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            int diff = i - j;
            if (diff < 0) diff = -diff;
            if (diff >= MIN_SEP) ++eligible;
        }
    }
    double rate = eligible == 0 ? 0.0 : static_cast<double>(ones) / static_cast<double>(eligible);

    // Diagonal lines: constant i-j.
    long long diag_ones = 0;
    long long diag_lines = 0;
    int diag_max = 0;
    std::vector<long long> diag_hist(static_cast<std::size_t>(N) + 1, 0);

    #pragma omp parallel
    {
        std::vector<long long> local_hist(static_cast<std::size_t>(N) + 1, 0);
        long long local_diag_ones = 0;
        long long local_diag_lines = 0;
        int local_diag_max = 0;
        #pragma omp for schedule(static)
        for (int d = -(N - 1); d <= N - 1; ++d) {
            int i_start = d > 0 ? d : 0;
            int i_end = d > 0 ? N - 1 : N - 1 + d; // inclusive; j = i-d
            int run = 0;
            for (int i = i_start; i <= i_end; ++i) {
                int j = i - d;
                bool val = R[static_cast<std::size_t>(i) * static_cast<std::size_t>(N) + static_cast<std::size_t>(j)] != 0;
                if (val) {
                    ++run;
                } else {
                    if (run >= DIAG_MIN) {
                        local_hist[static_cast<std::size_t>(run)] += 1;
                        local_diag_ones += run;
                        ++local_diag_lines;
                        if (run > local_diag_max) local_diag_max = run;
                    }
                    run = 0;
                }
            }
            if (run >= DIAG_MIN) {
                local_hist[static_cast<std::size_t>(run)] += 1;
                local_diag_ones += run;
                ++local_diag_lines;
                if (run > local_diag_max) local_diag_max = run;
            }
        }
        #pragma omp critical
        {
            diag_ones += local_diag_ones;
            diag_lines += local_diag_lines;
            if (local_diag_max > diag_max) diag_max = local_diag_max;
            for (int len = 0; len <= N; ++len) {
                diag_hist[static_cast<std::size_t>(len)] += local_hist[static_cast<std::size_t>(len)];
            }
        }
    }

    double determinism = ones == 0 ? 0.0 : static_cast<double>(diag_ones) / static_cast<double>(ones);
    double diagonal_mean = diag_lines == 0 ? 0.0 : static_cast<double>(diag_ones) / static_cast<double>(diag_lines);
    double entropy = 0.0;
    if (diag_lines > 0) {
        for (int len = 0; len <= N; ++len) {
            long long cnt = diag_hist[static_cast<std::size_t>(len)];
            if (cnt > 0) {
                double p = static_cast<double>(cnt) / static_cast<double>(diag_lines);
                entropy += -p * std::log(p);
            }
        }
    }

    // Vertical lines: fixed column j, consecutive i.
    long long vert_ones = 0;
    long long vert_lines = 0;
    int vert_max = 0;
    #pragma omp parallel reduction(+:vert_ones) reduction(+:vert_lines) reduction(max:vert_max)
    {
        #pragma omp for schedule(static)
        for (int j = 0; j < N; ++j) {
            int run = 0;
            for (int i = 0; i < N; ++i) {
                bool val = R[static_cast<std::size_t>(i) * static_cast<std::size_t>(N) + static_cast<std::size_t>(j)] != 0;
                if (val) {
                    ++run;
                } else {
                    if (run >= VERT_MIN) {
                        vert_ones += run;
                        ++vert_lines;
                        if (run > vert_max) vert_max = run;
                    }
                    run = 0;
                }
            }
            if (run >= VERT_MIN) {
                vert_ones += run;
                ++vert_lines;
                if (run > vert_max) vert_max = run;
            }
        }
    }

    double laminarity = ones == 0 ? 0.0 : static_cast<double>(vert_ones) / static_cast<double>(ones);
    double vertical_mean = vert_lines == 0 ? 0.0 : static_cast<double>(vert_ones) / static_cast<double>(vert_lines);

    // Transitivity via bitsets.
    const int W = (N + 63) / 64;
    std::vector<std::vector<unsigned long long>> bits(static_cast<std::size_t>(N), std::vector<unsigned long long>(static_cast<std::size_t>(W), 0ULL));
    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            std::size_t base = static_cast<std::size_t>(i) * static_cast<std::size_t>(N);
            for (int j = 0; j < N; ++j) {
                if (R[base + static_cast<std::size_t>(j)] != 0) {
                    bits[static_cast<std::size_t>(i)][static_cast<std::size_t>(j / 64)] |= (1ULL << (j % 64));
                }
            }
        }
    }

    long long trans_num = 0;
    long long trans_den = 0;
    #pragma omp parallel reduction(+:trans_num) reduction(+:trans_den)
    {
        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            long long d = 0;
            std::size_t base = static_cast<std::size_t>(i) * static_cast<std::size_t>(N);
            for (int j = 0; j < N; ++j) {
                if (R[base + static_cast<std::size_t>(j)] != 0) ++d;
            }
            trans_den += d * (d - 1);
            for (int j = 0; j < N; ++j) {
                if (R[base + static_cast<std::size_t>(j)] == 0) continue;
                const std::vector<unsigned long long> &bi = bits[static_cast<std::size_t>(i)];
                const std::vector<unsigned long long> &bj = bits[static_cast<std::size_t>(j)];
                long long inter = 0;
                for (int w = 0; w < W; ++w) {
                    inter += __builtin_popcountll(bi[static_cast<std::size_t>(w)] & bj[static_cast<std::size_t>(w)]);
                }
                trans_num += inter;
            }
        }
    }
    double transitivity = trans_den == 0 ? 0.0 : static_cast<double>(trans_num) / static_cast<double>(trans_den);

    std::ofstream fout("results.json");
    if (!fout) {
        return 1;
    }
    fout << "{\n";
    fout << "\"ones\": " << ones << ",\n";
    fout << "\"rate\": " << std::setprecision(17) << std::fixed << rate << ",\n";
    fout << "\"determinism\": " << determinism << ",\n";
    fout << "\"diagonal_mean\": " << diagonal_mean << ",\n";
    fout << "\"diagonal_max\": " << diag_max << ",\n";
    fout << "\"entropy\": " << entropy << ",\n";
    fout << "\"laminarity\": " << laminarity << ",\n";
    fout << "\"vertical_mean\": " << vertical_mean << ",\n";
    fout << "\"vertical_max\": " << vert_max << ",\n";
    fout << "\"transitivity\": " << transitivity << "\n";
    fout << "}\n";
    return 0;
}
