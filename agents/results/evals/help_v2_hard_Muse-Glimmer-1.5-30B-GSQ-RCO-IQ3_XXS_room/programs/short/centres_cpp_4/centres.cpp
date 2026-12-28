#include <complex>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>
#include <algorithm>
#include <limits>

using Complex = std::complex<long double>;
const long double PI = 3.141592653589793238462643383279502884L;

// Evaluate P(c)=z12 and its derivative dP/dc.
// z0=0, z_n = z_{n-1}^2 + c ; d0=0, d_n = 2*z_{n-1}*d_{n-1}+1
void evalPD(const Complex& c, Complex& p, Complex& dp) {
    Complex z(0.0L, 0.0L);
    Complex d(0.0L, 0.0L);
    for (int n = 0; n < 12; ++n) {
        d = 2.0L * z * d + Complex(1.0L, 0.0L);
        z = z * z + c;
    }
    p = z;
    dp = d;
}

void evalZ(const Complex& c, std::vector<Complex>& zs) {
    zs.assign(13, Complex(0.0L, 0.0L));
    Complex z(0.0L, 0.0L);
    zs[0] = z;
    for (int n = 1; n <= 12; ++n) {
        z = z * z + c;
        zs[n] = z;
    }
}

// Winding number of P around rectangle boundary (CCW).
// Returns -1 if ambiguous / unresolved.
int winding(const long double x0, const long double x1,
            const long double y0, const long double y1) {
    long double prev_count = 0.0L;
    bool have_prev = false;
    int M = 256;
    for (int iter = 0; iter < 14; ++iter) {
        long double sum = 0.0L;
        long double max_delta = 0.0L;
        bool bad = false;
        Complex prev_p(0.0L, 0.0L);
        bool first = true;
        // Traverse 4 edges, M points per edge, excluding endpoint.
        for (int edge = 0; edge < 4; ++edge) {
            for (int i = 0; i < M; ++i) {
                long double t = static_cast<long double>(i) / static_cast<long double>(M);
                long double x, y;
                if (edge == 0) { x = x0 + (x1 - x0) * t; y = y0; }
                else if (edge == 1) { x = x1; y = y0 + (y1 - y0) * t; }
                else if (edge == 2) { x = x1 - (x1 - x0) * t; y = y1; }
                else { x = x0; y = y1 - (y1 - y0) * t; }
                Complex p, dp;
                evalPD(Complex(x, y), p, dp);
                if (std::abs(p) == 0.0L || std::abs(p) < 1e-18L) {
                    bad = true;
                }
                if (!first) {
                    long double delta = std::arg(p / prev_p);
                    // std::arg returns in (-pi, pi]
                    if (std::abs(delta) > max_delta) max_delta = std::abs(delta);
                    sum += delta;
                }
                first = false;
                prev_p = p;
            }
        }
        // Close the loop: last point to first point.
        // The first sampled point is (x0,y0); compute its P again.
        {
            Complex p, dp;
            evalPD(Complex(x0, y0), p, dp);
            if (std::abs(p) == 0.0L || std::abs(p) < 1e-18L) bad = true;
            long double delta = std::arg(p / prev_p);
            if (std::abs(delta) > max_delta) max_delta = std::abs(delta);
            sum += delta;
        }
        if (bad) {
            return -1;
        }
        long double cnt = sum / (2.0L * PI);
        long long rounded = std::llround(cnt);
        if (std::abs(cnt - static_cast<long double>(rounded)) > 0.05L) {
            // Not an integer: unreliable sampling.
            if (M >= 65536) return -1;
            M *= 2;
            continue;
        }
        if (max_delta > 0.25L) {
            if (M >= 65536) return -1;
            M *= 2;
            continue;
        }
        if (have_prev && prev_count == static_cast<long double>(rounded)) {
            return static_cast<int>(rounded);
        }
        prev_count = static_cast<long double>(rounded);
        have_prev = true;
        if (M >= 65536) return -1;
        M *= 2;
    }
    return -1;
}

bool newton_refine(const Complex& start, Complex& root_out) {
    Complex c = start;
    for (int it = 0; it < 100; ++it) {
        Complex p, dp;
        evalPD(c, p, dp);
        if (std::abs(dp) == 0.0L) return false;
        Complex step = p / dp;
        c -= step;
        if (std::abs(step) < 1e-19L) {
            Complex p2, dp2;
            evalPD(c, p2, dp2);
            if (std::abs(p2) < 1e-12L) {
                root_out = c;
                return true;
            }
            // Continue a bit if residual not yet small.
            if (it > 20) {
                if (std::abs(p2) < 1e-10L) {
                    root_out = c;
                    return true;
                }
                return false;
            }
        }
    }
    Complex p, dp;
    evalPD(c, p, dp);
    if (std::abs(p) < 1e-12L) {
        root_out = c;
        return true;
    }
    return false;
}

struct Box {
    long double x0, x1, y0, y1;
    int depth;
};

void split_box(const Box& b, std::vector<Box>& out) {
    long double shift = (b.depth % 2 == 0) ? 0.007L : -0.007L;
    long double sx = b.x0 + (b.x1 - b.x0) * (0.5L + shift);
    long double sy = b.y0 + (b.y1 - b.y0) * (0.5L + shift);
    out.push_back(Box{b.x0, sx, b.y0, sy, b.depth + 1});
    out.push_back(Box{sx, b.x1, b.y0, sy, b.depth + 1});
    out.push_back(Box{b.x0, sx, sy, b.y1, b.depth + 1});
    out.push_back(Box{sx, b.x1, sy, b.y1, b.depth + 1});
}

int main() {
    std::vector<Complex> roots;
    std::vector<Box> stack;
    stack.push_back(Box{-2.0L, 2.0L, -2.0L, 2.0L, 0});
    long long visited = 0;
    long long dropped_ambig = 0, dropped_newton = 0, dropped_outside = 0;
    while (!stack.empty()) {
        Box b = stack.back();
        stack.pop_back();
        ++visited;
        long double width = b.x1 - b.x0;
        int cnt = winding(b.x0, b.x1, b.y0, b.y1);
        if (cnt == 0) continue;
        if (cnt == -1) {
            if (width <= 1e-6L) ++dropped_ambig;
            if (width > 1e-6L) {
                std::vector<Box> children;
                split_box(b, children);
                for (auto& ch : children) stack.push_back(ch);
            }
            continue;
        }
        if (cnt > 1 || width > 0.005L) {
            if (width <= 1e-6L) ++dropped_ambig;
            if (width > 1e-6L) {
                std::vector<Box> children;
                split_box(b, children);
                for (auto& ch : children) stack.push_back(ch);
            }
            continue;
        }
        // cnt == 1 and small box: Newton from centre.
        Complex centre((b.x0 + b.x1) * 0.5L, (b.y0 + b.y1) * 0.5L);
        Complex root;
        bool ok = newton_refine(centre, root);
        if (!ok) {
            if (width <= 1e-6L) ++dropped_newton;
            if (width > 1e-6L) {
                std::vector<Box> children;
                split_box(b, children);
                for (auto& ch : children) stack.push_back(ch);
            }
            continue;
        }
        // Root must lie inside the box.
        if (root.real() < b.x0 - 1e-12L || root.real() > b.x1 + 1e-12L ||
            root.imag() < b.y0 - 1e-12L || root.imag() > b.y1 + 1e-12L) {
            if (width <= 1e-6L) ++dropped_outside;
            if (width > 1e-6L) {
                std::vector<Box> children;
                split_box(b, children);
                for (auto& ch : children) stack.push_back(ch);
            }
            continue;
        }
        roots.push_back(root);
    }
    std::cerr << "visited boxes: " << visited << " raw roots: " << roots.size()
              << " dropped ambig=" << dropped_ambig << " newton=" << dropped_newton
              << " outside=" << dropped_outside << "\n";

    // Filter exact period 12: none of z1..z11 may be zero.
    std::vector<Complex> exact;
    for (auto& c : roots) {
        std::vector<Complex> zs;
        evalZ(c, zs);
        bool bad = false;
        for (int k = 1; k <= 11; ++k) {
            if (std::abs(zs[k]) < 1e-9L) bad = true;
        }
        if (!bad) exact.push_back(c);
    }
    std::cerr << "exact roots: " << exact.size() << "\n";

    // Deduplicate (should not happen).
    std::sort(exact.begin(), exact.end(), [](const Complex& a, const Complex& b) {
        if (std::abs(a.real() - b.real()) > 1e-12L) return a.real() < b.real();
        return a.imag() < b.imag();
    });
    std::vector<Complex> uniq;
    for (auto& c : exact) {
        if (!uniq.empty() && std::abs(c - uniq.back()) < 1e-10L) continue;
        uniq.push_back(c);
    }
    exact.swap(uniq);

    long long real_count = 0;
    std::ofstream out("centres.csv");
    out << "x,y\n";
    out << std::fixed << std::setprecision(17);
    for (auto& c : exact) {
        long double x = c.real();
        long double y = c.imag();
        if (std::abs(y) < 1e-12L) {
            y = 0.0L;
            ++real_count;
        }
        // Avoid "-0.000..." for real part zero.
        if (x == 0.0L) x = 0.0L;
        out << static_cast<double>(x) << "," << static_cast<double>(y) << "\n";
    }
    out.close();

    std::ofstream j("results.json");
    j << "{\"centres\": " << exact.size() << ", \"real\": " << real_count << "}\n";
    j.close();
    return 0;
}
