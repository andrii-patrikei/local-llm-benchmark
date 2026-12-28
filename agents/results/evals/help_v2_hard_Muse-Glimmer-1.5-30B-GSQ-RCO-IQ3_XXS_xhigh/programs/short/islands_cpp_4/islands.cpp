#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>

namespace {

constexpr int W = 20480;
constexpr int H = 20481;
constexpr int HALF_ROWS = 10241; // rows 0..10240
constexpr int AXIS_ROW = 10240;
constexpr int MAX_ITER = 1000;
constexpr int WORDS_PER_ROW = W / 64; // 320

// Return 0 for land, otherwise the escape step (1..MAX_ITER).
inline int classify(double x, double y) {
    double re = 0.0;
    double im = 0.0;
    double prev_re = 0.0;
    double prev_im = 0.0;
    double prev2_re = 0.0;
    double prev2_im = 0.0;
    bool has_prev2 = false;
    for (int step = 1; step <= MAX_ITER; ++step) {
        double new_re = re * re - im * im + x;
        double new_im = 2.0 * re * im + y;
        re = new_re;
        im = new_im;
        if (re * re + im * im > 4.0) {
            return step;
        }
        // Exact repeat of a previous state: the deterministic orbit
        // then repeats forever, so it can never escape.
        if (re == prev_re && im == prev_im) {
            return 0;
        }
        if (has_prev2 && re == prev2_re && im == prev2_im) {
            return 0;
        }
        prev2_re = prev_re;
        prev2_im = prev_im;
        prev_re = re;
        prev_im = im;
        has_prev2 = true;
    }
    return 0;
}

struct Island {
    long long size = 0;
    int left = 0;
    int right = 0;
    int top = 0;
    int bottom = 0;
};

bool island_less(const Island &a, const Island &b) {
    if (a.size != b.size) {
        return a.size > b.size;
    }
    if (a.top != b.top) {
        return a.top < b.top;
    }
    return a.left < b.left;
}

} // namespace

int main() {
    const std::size_t total_cells = static_cast<std::size_t>(H) * static_cast<std::size_t>(W);
    const std::size_t total_words = (total_cells + 63) / 64;
    std::vector<std::uint64_t> land_bits(total_words, 0);

    unsigned long long land_nonaxis = 0;
    unsigned long long land_axis = 0;
    unsigned long long water_nonaxis = 0;
    unsigned long long water_axis = 0;

    // Compute only the upper half (rows 0..10240); the lower half is
    // the mirror image in the real axis. In double arithmetic the
    // real parts of the orbits coincide and the imaginary parts
    // are negated, so escape steps are identical.
#pragma omp parallel for reduction(+:land_nonaxis, land_axis, water_nonaxis, water_axis)
    for (int i = 0; i < HALF_ROWS; ++i) {
        const double y = static_cast<double>(AXIS_ROW - i) / 8192.0;
        std::uint64_t *row_words = &land_bits[static_cast<std::size_t>(i) * WORDS_PER_ROW];
        unsigned long long row_land = 0;
        unsigned long long row_water_sum = 0;
        for (int j = 0; j < W; ++j) {
            const double x = -2.0 + static_cast<double>(j) / 8192.0;
            const int result = classify(x, y);
            if (result == 0) {
                row_land += 1;
                row_words[j / 64] |= (std::uint64_t(1) << (j % 64));
            } else {
                row_water_sum += static_cast<unsigned long long>(result);
            }
        }
        if (i == AXIS_ROW) {
            land_axis += row_land;
            water_axis += row_water_sum;
        } else {
            land_nonaxis += row_land;
            water_nonaxis += row_water_sum;
        }
    }

    // Mirror the upper half into the lower half.
    for (int i = 0; i < AXIS_ROW; ++i) {
        const int mirror = H - 1 - i;
        const std::size_t src = static_cast<std::size_t>(i) * WORDS_PER_ROW;
        const std::size_t dst = static_cast<std::size_t>(mirror) * WORDS_PER_ROW;
        for (int k = 0; k < WORDS_PER_ROW; ++k) {
            land_bits[dst + k] = land_bits[src + k];
        }
    }

    const unsigned long long land_total = 2ULL * land_nonaxis + land_axis;
    const unsigned long long total_water = 2ULL * water_nonaxis + water_axis;

    // Connected components (4-neighbour) by flood fill.
    std::vector<std::uint64_t> visited(total_words, 0);
    std::vector<Island> islands;
    std::vector<int> stack;
    stack.reserve(1024 * 1024);

    auto is_land = [&](int idx) -> bool {
        return (land_bits[static_cast<std::size_t>(idx) >> 6] >> (idx & 63)) & 1ULL;
    };
    auto is_visited = [&](int idx) -> bool {
        return (visited[static_cast<std::size_t>(idx) >> 6] >> (idx & 63)) & 1ULL;
    };
    auto mark_visited = [&](int idx) {
        visited[static_cast<std::size_t>(idx) >> 6] |= (std::uint64_t(1) << (idx & 63));
    };

    for (int i = 0; i < H; ++i) {
        for (int j = 0; j < W; ++j) {
            const int idx = i * W + j;
            if (!is_land(idx) || is_visited(idx)) {
                continue;
            }
            Island cur;
            cur.left = j;
            cur.right = j;
            cur.top = i;
            cur.bottom = i;
            cur.size = 0;
            stack.clear();
            stack.push_back(idx);
            mark_visited(idx);
            while (!stack.empty()) {
                const int cur_idx = stack.back();
                stack.pop_back();
                const int r = cur_idx / W;
                const int c = cur_idx % W;
                cur.size += 1;
                if (c < cur.left) cur.left = c;
                if (c > cur.right) cur.right = c;
                if (r < cur.top) cur.top = r;
                if (r > cur.bottom) cur.bottom = r;
                if (r > 0) {
                    const int nidx = cur_idx - W;
                    if (is_land(nidx) && !is_visited(nidx)) {
                        mark_visited(nidx);
                        stack.push_back(nidx);
                    }
                }
                if (r + 1 < H) {
                    const int nidx = cur_idx + W;
                    if (is_land(nidx) && !is_visited(nidx)) {
                        mark_visited(nidx);
                        stack.push_back(nidx);
                    }
                }
                if (c > 0) {
                    const int nidx = cur_idx - 1;
                    if (is_land(nidx) && !is_visited(nidx)) {
                        mark_visited(nidx);
                        stack.push_back(nidx);
                    }
                }
                if (c + 1 < W) {
                    const int nidx = cur_idx + 1;
                    if (is_land(nidx) && !is_visited(nidx)) {
                        mark_visited(nidx);
                        stack.push_back(nidx);
                    }
                }
            }
            islands.push_back(cur);
        }
    }

    std::sort(islands.begin(), islands.end(), island_less);

    unsigned long long single_count = 0;
    for (const Island &isl : islands) {
        if (isl.size == 1) {
            ++single_count;
        }
    }

    {
        std::ofstream out("islands.csv");
        out << "size,left,right,top,bottom\n";
        const std::size_t take = islands.size() < 200 ? islands.size() : 200;
        for (std::size_t k = 0; k < take; ++k) {
            out << islands[k].size << ',' << islands[k].left << ',' << islands[k].right
                << ',' << islands[k].top << ',' << islands[k].bottom << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"land\": " << land_total << ", \"islands\": " << islands.size()
            << ", \"single\": " << single_count << ", \"total\": " << total_water << "}\n";
    }
    return 0;
}
