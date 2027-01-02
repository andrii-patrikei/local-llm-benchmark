// cpu_skip orbit jumps starts W H N step s levels out threads      fp64, one point at a time in every thread (no AVX-512)
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <omp.h>
#include "skip.h"
template <class T> std::vector<T> get(const char *n) {
  FILE *f = fopen(n, "rb"); if (!f) { perror(n); exit(1); }
  fseek(f, 0, SEEK_END); std::vector<T> v(ftell(f) / sizeof(T)); rewind(f); if (fread(v.data(), sizeof(T), v.size(), f) != v.size()) exit(1); fclose(f); return v;
}
int main(int k, char **v) {
  if (k != 12) return 2;
  auto Z = get<double>(v[1]); auto J = get<Jump<double>>(v[2]); auto st = get<int>(v[3]);
  int W = atoi(v[4]), H = atoi(v[5]), N = atoi(v[6]), lev = atoi(v[9]); double step = atof(v[7]), s = atof(v[8]); omp_set_num_threads(atoi(v[11]));
  std::vector<int> o(size_t(W) * H); std::vector<double> t;
  for (int i = 0; i < 3; i++) { double a = omp_get_wtime();
#pragma omp parallel for schedule(dynamic, 1)
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++)
      o[size_t(y) * W + x] = skip_px<double>(Z.data(), Z.size() / 2, J.data(), st.data(), lev, s, (x - W / 2 + .5) * step, (y - H / 2 + .5) * step, N, 0);
    t.push_back(omp_get_wtime() - a); }
  std::sort(t.begin(), t.end()); printf("%.9g\n", t[1]);
  FILE *f = fopen(v[10], "wb"); if (!f || fwrite(o.data(), 4, o.size(), f) != o.size()) return 1; fclose(f);
}
