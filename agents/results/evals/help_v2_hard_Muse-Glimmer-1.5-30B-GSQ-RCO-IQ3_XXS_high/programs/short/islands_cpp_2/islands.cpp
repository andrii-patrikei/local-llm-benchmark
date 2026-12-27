#include <cstdint>
#include <vector>
#include <algorithm>
#include <fstream>
#include <iostream>

struct Comp {
    std::int64_t size;
    int left;
    int right;
    int top;
    int bottom;
};

static inline bool get_bit(const std::vector<std::uint64_t> &bits, std::size_t idx) {
    return (bits[idx >> 6] >> (idx & 63ULL)) & 1ULL;
}

static inline void set_bit(std::vector<std::uint64_t> &bits, std::size_t idx) {
    bits[idx >> 6] |= (1ULL << (idx & 63ULL));
}

static void compute_row(int row, std::vector<std::uint64_t> &mask,
                        std::int64_t &land_count, std::int64_t &water_sum) {
    const double y = (10240.0 - (double)row) * (1.0 / 8192.0);
    double x = -2.0;
    const double step = 1.0 / 8192.0;
    const std::size_t base = (std::size_t)row * 20480ULL;
    const double y2 = y * y;
    for (int j = 0; j < 20480; ++j) {
        bool is_land = false;
        std::int64_t count = 0;
        if (x * x + y2 > 4.0) {
            count = 1;
        } else {
            double dx = x + 1.0;
            if (dx * dx + y2 < 0.0625) {
                is_land = true;
            } else {
                double a = x - 0.25;
                double q = a * a + y2;
                double lhs = q * (q + a);
                double rhs = 0.25 * y2;
                if (lhs < rhs - 1e-12) {
                    is_land = true;
                } else {
                    double re = 0.0;
                    double im = 0.0;
                    bool escaped = false;
                    for (int step_iter = 1; step_iter <= 1000; ++step_iter) {
                        double new_re = re * re - im * im + x;
                        double new_im = 2.0 * re * im + y;
                        re = new_re;
                        im = new_im;
                        if (re * re + im * im > 4.0) {
                            count = step_iter;
                            escaped = true;
                            break;
                        }
                    }
                    if (!escaped) {
                        is_land = true;
                    }
                }
            }
        }
        if (is_land) {
            set_bit(mask, base + (std::size_t)j);
            ++land_count;
        } else {
            water_sum += count;
        }
        x += step;
    }
}

int main() {
    const std::size_t upper_words = (std::size_t)10241 * 320ULL;
    std::vector<std::uint64_t> upper_mask(upper_words, 0ULL);

    std::int64_t axis_land = 0;
    std::int64_t axis_water = 0;
    compute_row(10240, upper_mask, axis_land, axis_water);

    std::int64_t upper_land = 0;
    std::int64_t upper_water = 0;
#pragma omp parallel for reduction(+:upper_land, upper_water) schedule(static)
    for (int row = 0; row < 10240; ++row) {
        std::int64_t local_land = 0;
        std::int64_t local_water = 0;
        compute_row(row, upper_mask, local_land, local_water);
        upper_land += local_land;
        upper_water += local_water;
    }

    std::int64_t total_land = axis_land + 2LL * upper_land;
    std::int64_t total_water = axis_water + 2LL * upper_water;

    const std::size_t full_words = (std::size_t)20481 * 320ULL;
    std::vector<std::uint64_t> full_mask(full_words, 0ULL);
    // rows 0..10240 are the same
    for (std::size_t w = 0; w < (std::size_t)10241 * 320ULL; ++w) {
        full_mask[w] = upper_mask[w];
    }
    // mirror rows 10241..20480
    for (int row = 10241; row <= 20480; ++row) {
        int src = 20480 - row;
        std::size_t dst_base = (std::size_t)row * 320ULL;
        std::size_t src_base = (std::size_t)src * 320ULL;
        for (std::size_t k = 0; k < 320ULL; ++k) {
            full_mask[dst_base + k] = upper_mask[src_base + k];
        }
    }
    upper_mask.clear();
    upper_mask.shrink_to_fit();

    std::vector<std::uint64_t> visited(full_words, 0ULL);
    std::vector<Comp> comps;
    comps.reserve(10000);
    std::vector<std::uint32_t> queue(65536, 0U);
    std::size_t q_head = 0;
    std::size_t q_tail = 0;
    std::size_t q_count = 0;

    std::int64_t island_count = 0;
    std::int64_t single_count = 0;

    for (int i = 0; i <= 20480; ++i) {
        const std::size_t row_base = (std::size_t)i * 20480ULL;
        for (int j = 0; j < 20480; ++j) {
            std::size_t idx = row_base + (std::size_t)j;
            if (!get_bit(full_mask, idx) || get_bit(visited, idx)) {
                continue;
            }
            // BFS with a circular buffer (frontier only, not whole island)
            auto push_q = [&](std::uint32_t code) {
                if (q_count == queue.size()) {
                    std::vector<std::uint32_t> bigger(queue.size() * 2, 0U);
                    for (std::size_t k = 0; k < q_count; ++k) {
                        bigger[k] = queue[(q_head + k) % queue.size()];
                    }
                    queue.swap(bigger);
                    q_head = 0;
                    q_tail = q_count;
                }
                queue[q_tail] = code;
                q_tail = (q_tail + 1) % queue.size();
                ++q_count;
            };
            q_head = 0;
            q_tail = 0;
            q_count = 0;
            std::uint32_t start = ((std::uint32_t)i << 15) | (std::uint32_t)j;
            queue[q_tail] = start;
            q_tail = (q_tail + 1) % queue.size();
            ++q_count;
            set_bit(visited, idx);
            std::int64_t sz = 0;
            int left = j;
            int right = j;
            int top = i;
            int bottom = i;
            while (q_count > 0) {
                std::uint32_t code = queue[q_head];
                q_head = (q_head + 1) % queue.size();
                --q_count;
                int ci = (int)(code >> 15);
                int cj = (int)(code & 32767U);
                ++sz;
                if (cj < left) left = cj;
                if (cj > right) right = cj;
                if (ci < top) top = ci;
                if (ci > bottom) bottom = ci;
                // left neighbour
                if (cj > 0) {
                    std::size_t nidx = (std::size_t)ci * 20480ULL + (std::size_t)(cj - 1);
                    if (get_bit(full_mask, nidx) && !get_bit(visited, nidx)) {
                        set_bit(visited, nidx);
                        push_q(((std::uint32_t)ci << 15) | (std::uint32_t)(cj - 1));
                    }
                }
                if (cj < 20479) {
                    std::size_t nidx = (std::size_t)ci * 20480ULL + (std::size_t)(cj + 1);
                    if (get_bit(full_mask, nidx) && !get_bit(visited, nidx)) {
                        set_bit(visited, nidx);
                        push_q(((std::uint32_t)ci << 15) | (std::uint32_t)(cj + 1));
                    }
                }
                if (ci > 0) {
                    std::size_t nidx = (std::size_t)(ci - 1) * 20480ULL + (std::size_t)cj;
                    if (get_bit(full_mask, nidx) && !get_bit(visited, nidx)) {
                        set_bit(visited, nidx);
                        push_q(((std::uint32_t)(ci - 1) << 15) | (std::uint32_t)cj);
                    }
                }
                if (ci < 20480) {
                    std::size_t nidx = (std::size_t)(ci + 1) * 20480ULL + (std::size_t)cj;
                    if (get_bit(full_mask, nidx) && !get_bit(visited, nidx)) {
                        set_bit(visited, nidx);
                        push_q(((std::uint32_t)(ci + 1) << 15) | (std::uint32_t)cj);
                    }
                }
            }
            Comp c;
            c.size = sz;
            c.left = left;
            c.right = right;
            c.top = top;
            c.bottom = bottom;
            comps.push_back(c);
            ++island_count;
            if (sz == 1) {
                ++single_count;
            }
        }
    }

    std::sort(comps.begin(), comps.end(), [](const Comp &a, const Comp &b) {
        if (a.size != b.size) return a.size > b.size;
        if (a.top != b.top) return a.top < b.top;
        return a.left < b.left;
    });

    {
        std::ofstream out("islands.csv");
        out << "size,left,right,top,bottom\n";
        std::size_t n = comps.size() < 200 ? comps.size() : 200;
        for (std::size_t k = 0; k < n; ++k) {
            out << comps[k].size << ',' << comps[k].left << ',' << comps[k].right
                << ',' << comps[k].top << ',' << comps[k].bottom << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"land\": " << total_land << ", \"islands\": " << island_count
            << ", \"single\": " << single_count << ", \"total\": " << total_water << "}\n";
    }
    return 0;
}
