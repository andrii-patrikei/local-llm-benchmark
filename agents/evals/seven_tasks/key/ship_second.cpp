// second way: one orbit of the middle with many digits (file), every point follows its small distance in double. |.| is taken apart by its sign cases
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace std;
static double diffabs(double c, double d) { if (c >= 0) return c + d >= 0 ? d : -d - 2 * c; return c + d > 0 ? d + 2 * c : -d; }    // |c + d| - |c|
int main(int, char** v) {
    const int W = 1800, H = 1200, N = 20000; const double w = 2e-31; vector<double> O(2 * (N + 2)); FILE* f = fopen(v[1], "rb"); size_t M = fread(O.data(), 16, N + 2, f); fclose(f);
    vector<uint16_t> o(W * H);
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < H; i++) for (int j = 0; j < W; j++) {
        double cx = (j - W / 2) * (w / W), cy = (i - H / 2) * (w / W), u = 0, t = 0; size_t m = 0; int r = 0;
        for (int n = 1; n <= N; n++) {
            double X = O[2 * m], Y = O[2 * m + 1], a = 2 * X * u + u * u - 2 * Y * t - t * t + cx, b = 2 * diffabs(X * Y, X * t + u * Y + u * t) + cy;
            u = a; t = b; m++; double x = O[2 * m] + u, y = O[2 * m + 1] + t, q = x * x + y * y; if (q > 4) { r = n; break; } if (q < u * u + t * t || m + 1 >= M) { u = x; t = y; m = 0; }
        }
        o[i * W + j] = r;
    }
    f = fopen(v[2], "wb"); fwrite(o.data(), 2, o.size(), f); fclose(f);
}
