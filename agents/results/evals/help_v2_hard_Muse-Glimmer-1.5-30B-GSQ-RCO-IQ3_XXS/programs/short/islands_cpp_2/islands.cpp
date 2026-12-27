#include <cstdint>
#include <cmath>
#include <fstream>
#include <vector>
#include <algorithm>
#include <iostream>

struct IslandStat {
    std::uint64_t size;
    int left;
    int right;
    int top;
    int bottom;
};

int main() {
    const int COLS = 20480;
    const int ROWS = 20481;
    const int HALF_ROWS = 10241; // i = 0..10240
    const int AXIS = 10240;
    const int WORDS_PER_ROW = COLS / 64; // 320

    // half bitset: rows 0..10240
    std::vector<std::uint64_t> half(HALF_ROWS * WORDS_PER_ROW, 0ULL);

    std::uint64_t sum_half = 0;
    std::uint64_t sum_axis = 0;

#pragma omp parallel for reduction(+:sum_half)
    for (int i = 0; i < HALF_ROWS; ++i) {
        const double y = (10240 - i) / 8192.0;
        std::uint64_t* rowbits = &half[(std::size_t)i * WORDS_PER_ROW];
        std::uint64_t local_sum = 0;
        for (int j = 0; j < COLS; ++j) {
            const double x = -2.0 + j / 8192.0;
            bool land = false;
            std::uint64_t cnt = 0;
            // Main cardioid shortcut (with safety margin)
            {
                double a = 1.0 - 4.0 * x;
                double b = -4.0 * y;
                double r = std::sqrt(a * a + b * b);
                if (r > 0.0) {
                    double sx = std::sqrt((r + a) * 0.5);
                    double sy = std::sqrt((r - a) * 0.5);
                    if (b < 0.0) sy = -sy;
                    double m1 = (1.0 + sx) * (1.0 + sx) + sy * sy;
                    double m2 = (1.0 - sx) * (1.0 - sx) + sy * sy;
                    if (m1 < 0.999999 || m2 < 0.999999) land = true;
                }
            }
            // Period-2 bulb disk shortcut
            if (!land) {
                double dx = x + 1.0;
                if (dx * dx + y * y < 0.0625 - 1e-12) land = true;
            }
            if (!land) {
                double re = 0.0;
                double im = 0.0;
                for (int step = 1; step <= 1000; ++step) {
                    double new_re = re * re - im * im + x;
                    double new_im = 2.0 * re * im + y;
                    re = new_re;
                    im = new_im;
                    if (re * re + im * im > 4.0) {
                        cnt = (std::uint64_t)step;
                        break;
                    }
                }
                if (cnt == 0) land = true;
            }
            if (land) {
                rowbits[j >> 6] |= (1ULL << (j & 63));
            } else {
                local_sum += cnt;
            }
        }
        sum_half += local_sum;
        if (i == AXIS) sum_axis = local_sum;
    }

    // Expand to full bitset
    std::vector<std::uint64_t> full((std::size_t)ROWS * WORDS_PER_ROW, 0ULL);
    for (int i = 0; i < HALF_ROWS; ++i) {
        std::uint64_t* src = &half[(std::size_t)i * WORDS_PER_ROW];
        std::uint64_t* dst = &full[(std::size_t)i * WORDS_PER_ROW];
        for (int w = 0; w < WORDS_PER_ROW; ++w) dst[w] = src[w];
        if (i < AXIS) {
            int mir = ROWS - 1 - i;
            std::uint64_t* dstm = &full[(std::size_t)mir * WORDS_PER_ROW];
            for (int w = 0; w < WORDS_PER_ROW; ++w) dstm[w] = src[w];
        }
    }
    // free half
    half.clear();
    half.shrink_to_fit();

    // land counts: half rows 0..10240 in full (first HALF_ROWS rows)
    std::uint64_t land_half = 0;
    for (int i = 0; i < HALF_ROWS; ++i) {
        std::uint64_t* row = &full[(std::size_t)i * WORDS_PER_ROW];
        for (int w = 0; w < WORDS_PER_ROW; ++w)
            land_half += (std::uint64_t)__builtin_popcountll(row[w]);
    }
    std::uint64_t land_axis = 0;
    {
        std::uint64_t* row = &full[(std::size_t)AXIS * WORDS_PER_ROW];
        for (int w = 0; w < WORDS_PER_ROW; ++w)
            land_axis += (std::uint64_t)__builtin_popcountll(row[w]);
    }
    std::uint64_t land = 2 * land_half - land_axis; // axis counted once in land_half
    std::uint64_t total_water = 2 * sum_half - sum_axis;

    // visited bitset
    std::vector<std::uint64_t> visited((std::size_t)ROWS * WORDS_PER_ROW, 0ULL);

    auto is_land = [&](std::uint32_t idx) -> bool {
        return (full[idx >> 6] >> (idx & 63)) & 1ULL;
    };
    auto is_visited = [&](std::uint32_t idx) -> bool {
        return (visited[idx >> 6] >> (idx & 63)) & 1ULL;
    };
    auto mark_visited = [&](std::uint32_t idx) {
        visited[idx >> 6] |= (1ULL << (idx & 63));
    };

    std::vector<IslandStat> islands;
    std::vector<std::uint32_t> stack;
    stack.reserve(1u << 20);

    for (int i = 0; i < ROWS; ++i) {
        for (int j = 0; j < COLS; ++j) {
            std::uint32_t idx = (std::uint32_t)i * (std::uint32_t)COLS + (std::uint32_t)j;
            if (!is_land(idx) || is_visited(idx)) continue;
            // flood fill DFS
            stack.clear();
            stack.push_back(idx);
            mark_visited(idx);
            std::uint64_t size = 0;
            int left = j, right = j, top = i, bottom = i;
            while (!stack.empty()) {
                std::uint32_t cur = stack.back();
                stack.pop_back();
                int r = (int)(cur / (std::uint32_t)COLS);
                int c = (int)(cur % (std::uint32_t)COLS);
                ++size;
                if (c < left) left = c;
                if (c > right) right = c;
                if (r < top) top = r;
                if (r > bottom) bottom = r;
                // neighbors
                if (r > 0) {
                    std::uint32_t n = cur - (std::uint32_t)COLS;
                    if (is_land(n) && !is_visited(n)) { mark_visited(n); stack.push_back(n); }
                }
                if (r + 1 < ROWS) {
                    std::uint32_t n = cur + (std::uint32_t)COLS;
                    if (is_land(n) && !is_visited(n)) { mark_visited(n); stack.push_back(n); }
                }
                if (c > 0) {
                    std::uint32_t n = cur - 1;
                    if (is_land(n) && !is_visited(n)) { mark_visited(n); stack.push_back(n); }
                }
                if (c + 1 < COLS) {
                    std::uint32_t n = cur + 1;
                    if (is_land(n) && !is_visited(n)) { mark_visited(n); stack.push_back(n); }
                }
            }
            islands.push_back(IslandStat{size, left, right, top, bottom});
        }
    }

    std::uint64_t single = 0;
    for (const auto& s : islands) if (s.size == 1) ++single;

    std::sort(islands.begin(), islands.end(), [](const IslandStat& a, const IslandStat& b) {
        if (a.size != b.size) return a.size > b.size;
        if (a.top != b.top) return a.top < b.top;
        return a.left < b.left;
    });

    {
        std::ofstream out("islands.csv");
        out << "size,left,right,top,bottom\n";
        std::size_t n = islands.size() < 200 ? islands.size() : 200;
        for (std::size_t k = 0; k < n; ++k) {
            out << islands[k].size << ',' << islands[k].left << ',' << islands[k].right
                << ',' << islands[k].top << ',' << islands[k].bottom << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"land\": " << land << ", \"islands\": " << islands.size()
            << ", \"single\": " << single << ", \"total\": " << total_water << "}\n";
    }
    return 0;
}
