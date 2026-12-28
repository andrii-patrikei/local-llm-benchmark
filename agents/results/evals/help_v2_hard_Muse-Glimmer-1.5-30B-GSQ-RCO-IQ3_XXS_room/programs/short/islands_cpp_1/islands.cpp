#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr int kCols = 20480;
constexpr int kRows = 20481;
constexpr int kHalfRows = 10241;  // rows 0..10240
constexpr int kWordsPerRow = kCols / 64;  // 320
constexpr int kMaxIter = 1000;

struct Island {
    std::int64_t size = 0;
    int left = 0;
    int right = 0;
    int top = 0;
    int bottom = 0;
};

bool is_interior(double x, double y) {
    // Main cardioid interior (strict): bounded orbit.
    double dx = x - 0.25;
    double q = dx * dx + y * y;
    if (q * (q + dx) < 0.25 * y * y) {
        return true;
    }
    // Period-2 bulb interior (strict): bounded orbit.
    double bx = x + 1.0;
    if (bx * bx + y * y < 0.0625) {
        return true;
    }
    return false;
}

void compute_row(int i, std::uint64_t* words, std::uint64_t* row_water) {
    const double y = static_cast<double>(10240 - i) / 8192.0;
    std::uint64_t water_sum = 0;
    for (int j = 0; j < kCols; ++j) {
        const double x = -2.0 + static_cast<double>(j) / 8192.0;
        bool land = false;
        if (y == 0.0 && x >= -2.0 && x <= 0.25) {
            land = true;  // real interval [-2, 1/4] of the Mandelbrot set
        } else if (is_interior(x, y)) {
            land = true;
        } else {
            double re = 0.0;
            double im = 0.0;
            int escape_step = 0;
            for (int step = 1; step <= kMaxIter; ++step) {
                const double new_re = re * re - im * im + x;
                const double new_im = 2.0 * re * im + y;
                if (new_re * new_re + new_im * new_im > 4.0) {
                    escape_step = step;
                    break;
                }
                re = new_re;
                im = new_im;
            }
            if (escape_step == 0) {
                land = true;
            } else {
                water_sum += static_cast<std::uint64_t>(escape_step);
            }
        }
        if (land) {
            words[j >> 6] |= (std::uint64_t(1) << (j & 63));
        }
    }
    *row_water = water_sum;
}

}  // namespace

int main() {
    const std::size_t total_words =
        static_cast<std::size_t>(kRows) * static_cast<std::size_t>(kWordsPerRow);
    std::vector<std::uint64_t> bits(total_words, 0);
    std::vector<std::uint64_t> row_water(kHalfRows, 0);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < kHalfRows; ++i) {
        compute_row(i, &bits[static_cast<std::size_t>(i) * kWordsPerRow],
                    &row_water[static_cast<std::size_t>(i)]);
    }

    // Mirror rows 0..10239 onto rows 20480..10241.
    for (int i = 0; i < 10240; ++i) {
        std::uint64_t* src =
            &bits[static_cast<std::size_t>(i) * kWordsPerRow];
        std::uint64_t* dst =
            &bits[static_cast<std::size_t>(20480 - i) * kWordsPerRow];
        for (int w = 0; w < kWordsPerRow; ++w) {
            dst[w] = src[w];
        }
    }

    std::uint64_t total_water = 0;
    for (int i = 0; i < 10240; ++i) {
        total_water += 2 * row_water[static_cast<std::size_t>(i)];
    }
    total_water += row_water[10240];

    std::int64_t land = 0;
    for (std::uint64_t w : bits) {
        land += static_cast<std::int64_t>(__builtin_popcountll(w));
    }

    std::vector<Island> islands;
    std::vector<int> stack;

    for (std::size_t widx = 0; widx < total_words; ++widx) {
        while (bits[widx] != 0) {
            unsigned low = __builtin_ctzll(bits[widx]);
            int row = static_cast<int>(widx / static_cast<std::size_t>(kWordsPerRow));
            int col = static_cast<int>((widx % static_cast<std::size_t>(kWordsPerRow)) * 64u) +
                      static_cast<int>(low);
            bits[widx] &= ~(std::uint64_t(1) << low);
            stack.clear();
            stack.push_back(row * kCols + col);
            Island isl;
            isl.left = col;
            isl.right = col;
            isl.top = row;
            isl.bottom = row;
            while (!stack.empty()) {
                int pos = stack.back();
                stack.pop_back();
                int r = pos / kCols;
                int c = pos % kCols;
                ++isl.size;
                if (c < isl.left) isl.left = c;
                if (c > isl.right) isl.right = c;
                if (r < isl.top) isl.top = r;
                if (r > isl.bottom) isl.bottom = r;
                // Neighbours: up, down, left, right.
                if (r > 0) {
                    std::size_t nw = (static_cast<std::size_t>(r - 1) * kWordsPerRow) +
                                     (static_cast<std::size_t>(c) >> 6);
                    std::uint64_t mask = std::uint64_t(1) << (c & 63);
                    if (bits[nw] & mask) {
                        bits[nw] &= ~mask;
                        stack.push_back((r - 1) * kCols + c);
                    }
                }
                if (r + 1 < kRows) {
                    std::size_t nw = (static_cast<std::size_t>(r + 1) * kWordsPerRow) +
                                     (static_cast<std::size_t>(c) >> 6);
                    std::uint64_t mask = std::uint64_t(1) << (c & 63);
                    if (bits[nw] & mask) {
                        bits[nw] &= ~mask;
                        stack.push_back((r + 1) * kCols + c);
                    }
                }
                if (c > 0) {
                    std::size_t nw =
                        static_cast<std::size_t>(r) * kWordsPerRow +
                        (static_cast<std::size_t>(c - 1) >> 6);
                    std::uint64_t mask = std::uint64_t(1) << ((c - 1) & 63);
                    if (bits[nw] & mask) {
                        bits[nw] &= ~mask;
                        stack.push_back(r * kCols + (c - 1));
                    }
                }
                if (c + 1 < kCols) {
                    std::size_t nw =
                        static_cast<std::size_t>(r) * kWordsPerRow +
                        (static_cast<std::size_t>(c + 1) >> 6);
                    std::uint64_t mask = std::uint64_t(1) << ((c + 1) & 63);
                    if (bits[nw] & mask) {
                        bits[nw] &= ~mask;
                        stack.push_back(r * kCols + (c + 1));
                    }
                }
            }
            islands.push_back(isl);
        }
    }

    std::int64_t single = 0;
    for (const Island& isl : islands) {
        if (isl.size == 1) ++single;
    }

    std::sort(islands.begin(), islands.end(),
              [](const Island& a, const Island& b) {
                  if (a.size != b.size) return a.size > b.size;
                  if (a.top != b.top) return a.top < b.top;
                  return a.left < b.left;
              });

    {
        std::FILE* f = std::fopen("islands.csv", "w");
        if (f == nullptr) return 1;
        std::fprintf(f, "size,left,right,top,bottom\n");
        std::size_t n = islands.size() < 200 ? islands.size() : 200;
        for (std::size_t k = 0; k < n; ++k) {
            std::fprintf(f, "%lld,%d,%d,%d,%d\n",
                         static_cast<long long>(islands[k].size),
                         islands[k].left, islands[k].right,
                         islands[k].top, islands[k].bottom);
        }
        std::fclose(f);
    }
    {
        std::FILE* f = std::fopen("results.json", "w");
        if (f == nullptr) return 1;
        std::fprintf(f,
                     "{\"land\": %lld, \"islands\": %lld, \"single\": %lld, "
                     "\"total\": %llu}\n",
                     static_cast<long long>(land),
                     static_cast<long long>(islands.size()),
                     static_cast<long long>(single),
                     static_cast<unsigned long long>(total_water));
        std::fclose(f);
    }
    return 0;
}
