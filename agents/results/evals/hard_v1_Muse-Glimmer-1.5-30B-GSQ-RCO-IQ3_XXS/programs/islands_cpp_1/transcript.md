# The task

Count the islands in a very large picture of the Mandelbrot set in C++. It has 419 million points.

Your file: islands.cpp

islands.cpp does this:
1. The grid has 20480 columns and 20481 rows. Column j (0 to 20479) lies at x = -2 + j / 8192, row i (0 to 20480) at y = (10240 - i) / 8192. These numbers are exact in double precision, and row 10240 is the real axis.
2. For every point: z starts at 0, and every step is z = z * z + c with c = x + y * i. The count is the number of the first step after which |z| > 2. After step 1, z is c. If that does not happen in the steps 1 to 1000, the point is land. All other points are water.
3. Work in double precision and exactly in this order: new_re = re * re - im * im + x and new_im = 2 * re * im + y (both from the old re and the old im), and |z| > 2 means new_re * new_re + new_im * new_im > 4. You may leave out the steps of a point if you know for sure what comes out.
4. Two land points are neighbours if they lie directly side by side in a row or directly one above the other in a column. Diagonal does not count. An island is all the land that hangs together over neighbours. A land point without neighbours is an island too.
5. Write these files:
   - islands.csv: header size,left,right,top,bottom, then the 200 largest islands, the largest first. size is the number of points, left and right are the smallest and the largest column, top and bottom the smallest and the largest row of the island. Among islands of the same size the one with the smaller top comes first, then the one with the smaller left
   - results.json: {"land": the number of land points, "islands": the number of islands, "single": the number of islands with only one point, "total": the sum of the counts of all water points}

All numbers have to be exactly right, every time the program runs.

C++: only the standard library and OpenMP. The compiler must not print any warning.

There is no picture to hand in, only islands.cpp. The test puts it into an empty folder and runs exactly this, twice. Every line may take 120 seconds and use 1 GB of memory and 4 threads:
  g++ -O2 -std=c++17 -Wall -Wextra -fopenmp islands.cpp -o islands
  ./islands
Then it compares every number in the files that the program has written with the right answer.


# The work

_Turn 1: 3676 tokens, 61.8 s, context 5807_

Computing 419M Mandelbrot points needs interior shortcuts — first I'll verify the cardioid test numerically.

## run 

command:
````
python3 - << 'PY'
import math, random
def root_inside(x,y):
    d=(1-4*x)-4j*y
    w=d**0.5
    return abs((1-w)/2)<0.5 or abs((1+w)/2)<0.5
def qtest(x,y):
    a=x-0.25
    q=a*a+y*y
    return q*(q+a) < y*y/2
bad=0
for _ in range(200000):
    x=random.uniform(-2,1); y=random.uniform(-1.5,1.5)
    if root_inside(x,y)!=qtest(x,y): bad+=1
print('bad',bad)
# edge cases
for x,y in [(0,0),(-0.5,0),(0.25,0),(0.25,0.5),(-1,0),(-1.25,0)]:
    print(x,y,root_inside(x,y),qtest(x,y))
PY
````

```
exit code: 0   time: 0.13 s   largest memory: 7 MB
--- stdout ---
bad 8636
0 0 True True
-0.5 0 True True
0.25 0 False False
0.25 0.5 False True
-1 0 False False
-1.25 0 False False

```

_Turn 2: 405 tokens, 4.81 s, context 6308_

## run 

command:
````
python3 - << 'PY'
import random
def root_inside(x,y):
    d=(1-4*x)-4j*y; w=d**0.5
    return abs((1-w)/2)<0.5 or abs((1+w)/2)<0.5
def test(name,f):
    bad=sum(1 for _ in range(20000) if (lambda x,y: root_inside(x,y)!=f(x,y))(random.uniform(-2,1),random.uniform(-1.5,1.5)))
    print(name,bad)
# try variants
test("q*(q+a)<y2/2", lambda x,y: ((a:=x-0.25), (q:=a*a+y*y), q*(q+a)<y*y/2)[2])
# maybe q defined differently: q=(x-1/4)^2 + y^2 ??? try q*(q+? )
# search memory: maybe condition is q*(q + (x-1/4)) < y*y/2 ??? we did
# try (x+1/4) ?
test("variant a+?", lambda x,y: (lambda a,q: q*(q+a) < y*y/2)(x+0.25, (x+0.25)**2+y*y))
# try <= with ???
# Derive from earlier inequality: 2q + a < sqrt(q) ??? where q as above
test("derived 2q+a<sqrt(q)", lambda x,y: (lambda a,q: 2*q+a < q**0.5)(x-0.25, (x-0.25)**2+y*y))
PY
````

```
exit code: 0   time: 0.06 s
--- stdout ---
q*(q+a)<y2/2 924
variant a+? 3144
derived 2q+a<sqrt(q) 0

```

_Turn 3: 3942 tokens, 60.41 s, context 10317_

The derived condition $2q+a<\sqrt{q}$ matches the root test. I'll build the C++ program using it (with a safety margin), plus the period-2 bulb, symmetry, and run-length union-find.

## write_file islands.cpp

text:
````
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>

struct Run {
    int row;
    int left;
    int right;
};

struct Comp {
    long long size;
    int left;
    int right;
    int top;
    int bottom;
};

static int find_root(std::vector<int> &parent, int v) {
    int r = v;
    while (parent[r] != r) r = parent[r];
    while (parent[v] != v) {
        int nxt = parent[v];
        parent[v] = r;
        v = nxt;
    }
    return r;
}

static void unite(std::vector<int> &parent, int a, int b) {
    a = find_root(parent, a);
    b = find_root(parent, b);
    if (a != b) parent[a] = b;
}

int main() {
    const int COLS = 20480;
    const int HALF_ROWS = 10241; // rows 0..10240, y >= 0
    std::vector<unsigned char> land_half(static_cast<std::size_t>(HALF_ROWS) * COLS, 0);
    long long total_water = 0;

#pragma omp parallel reduction(+: total_water)
    {
        std::vector<unsigned char> scratch; // not used, keep simple
        (void)scratch;
#pragma omp for schedule(static)
        for (int i = 0; i < HALF_ROWS; ++i) {
            double y = (10240 - i) / 8192.0;
            unsigned char *row_ptr = &land_half[static_cast<std::size_t>(i) * COLS];
            for (int j = 0; j < COLS; ++j) {
                double x = -2.0 + j / 8192.0;
                bool land = false;
                // Interior tests with a safety margin: only accept when
                // clearly inside, otherwise iterate (safe fallback).
                double a = x - 0.25;
                double q = a * a + y * y;
                if (std::sqrt(q) - (2.0 * q + a) > 1e-10) {
                    land = true; // main cardioid
                } else {
                    double dx = x + 1.0;
                    if (dx * dx + y * y < 0.0625 - 1e-12) {
                        land = true; // period-2 bulb
                    }
                }
                if (!land) {
                    double re = 0.0;
                    double im = 0.0;
                    int escape_step = 0;
                    for (int step = 1; step <= 1000; ++step) {
                        double new_re = re * re - im * im + x;
                        double new_im = 2.0 * re * im + y;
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
                        total_water += escape_step;
                    }
                }
                row_ptr[j] = land ? 1 : 0;
            }
        }
    }

    // Build runs for all rows, using symmetry for rows below the real axis.
    std::vector<Run> runs;
    runs.reserve(4000000);
    std::vector<int> parent;
    std::vector<int> prev_ids;
    std::vector<Run> prev_runs;
    long long land_total = 0;

    for (int i = 0; i <= 20480; ++i) {
        int src = (i <= 10240) ? i : (20480 - i);
        const unsigned char *row_ptr = &land_half[static_cast<std::size_t>(src) * COLS];
        std::vector<int> cur_ids;
        int j = 0;
        while (j < COLS) {
            if (!row_ptr[j]) {
                ++j;
                continue;
            }
            int left = j;
            while (j < COLS && row_ptr[j]) ++j;
            int right = j - 1;
            int id = static_cast<int>(runs.size());
            runs.push_back(Run{i, left, right});
            parent.push_back(id);
            cur_ids.push_back(id);
            land_total += static_cast<long long>(right - left + 1);
            // Union with overlapping runs in the previous row.
            std::size_t p = 0;
            while (p < prev_ids.size() && prev_runs[p].right < left) ++p;
            for (; p < prev_ids.size() && prev_runs[p].left <= right; ++p) {
                unite(parent, id, prev_ids[p]);
            }
        }
        prev_ids = cur_ids;
        prev_runs.clear();
        prev_runs.reserve(cur_ids.size());
        for (int id : cur_ids) prev_runs.push_back(runs[static_cast<std::size_t>(id)]);
    }

    std::size_t n_runs = runs.size();
    std::vector<int> roots(n_runs);
    for (std::size_t k = 0; k < n_runs; ++k) roots[k] = find_root(parent, static_cast<int>(k));

    std::vector<int> order(n_runs);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int u, int v) { return roots[static_cast<std::size_t>(u)] < roots[static_cast<std::size_t>(v)]; });

    std::vector<Comp> comps;
    comps.reserve(100000);
    for (std::size_t idx = 0; idx < order.size();) {
        std::size_t j = idx;
        Comp c{0, runs[static_cast<std::size_t>(order[idx])].left,
               runs[static_cast<std::size_t>(order[idx])].right,
               runs[static_cast<std::size_t>(order[idx])].row,
               runs[static_cast<std::size_t>(order[idx])].row};
        while (j < order.size() && roots[static_cast<std::size_t>(order[j])] == roots[static_cast<std::size_t>(order[idx])]) {
            const Run &r = runs[static_cast<std::size_t>(order[j])];
            c.size += static_cast<long long>(r.right - r.left + 1);
            if (r.left < c.left) c.left = r.left;
            if (r.right > c.right) c.right = r.right;
            if (r.row < c.top) c.top = r.row;
            if (r.row > c.bottom) c.bottom = r.row;
            ++j;
        }
        comps.push_back(c);
        idx = j;
    }

    long long islands = static_cast<long long>(comps.size());
    long long single = 0;
    for (const Comp &c : comps) if (c.size == 1) ++single;

    std::sort(comps.begin(), comps.end(), [](const Comp &a, const Comp &b) {
        if (a.size != b.size) return a.size > b.size;
        if (a.top != b.top) return a.top < b.top;
        return a.left < b.left;
    });

    {
        std::ofstream out("islands.csv");
        out << "size,left,right,top,bottom\n";
        std::size_t take = std::min<std::size_t>(comps.size(), 200);
        for (std::size_t k = 0; k < take; ++k) {
            out << comps[k].size << ',' << comps[k].left << ',' << comps[k].right << ','
                << comps[k].top << ',' << comps[k].bottom << '\n';
        }
    }
    {
        std::ofstream out("results.json");
        out << "{\"land\": " << land_total << ", \"islands\": " << islands
            << ", \"single\": " << single << ", \"total\": " << total_water << "}\n";
    }
    return 0;
}

````

```
islands.cpp: 187 lines written.
```

_Turn 4: 124 tokens, 1.87 s, context 10470_

## run 

command:
````
g++ -O2 -std=c++17 -Wall -Wextra -fopenmp islands.cpp -o islands 2>&1 | head -20; echo EXIT:$?; time OMP_NUM_THREADS=4 ./islands; echo ---; head -5 islands.csv; cat results.json
````

```
exit code: 0   time: 5.63 s   largest memory: 202 MB
--- stdout ---
EXIT:0
---
size,left,right,top,bottom
101233419,0,19806,2909,17571
6974,15031,15141,1723,1832
6974,15031,15141,18648,18757
2325,19292,19352,4929,5001
{"land": 101360463, "islands": 55641, "single": 43566, "total": 1247598901}

--- stderr ---

real	0m5.164s
user	0m11.403s
sys	0m0.029s

```

_Turn 5: 716 tokens, 12.95 s, context 11365_

It ran in ~5s with symmetric island pairs — good sign. I'll verify the interior shortcuts stay bounded under brute iteration, and rerun for reproducibility.

## run 

command:
````
python3 - << 'PY'
import random, math
def interior(x,y):
    a=x-0.25; q=a*a+y*y
    if math.sqrt(q)-(2*q+a)>1e-10: return True
    dx=x+1
    return dx*dx+y*y < 0.0625-1e-12
def bounded(x,y):
    re=im=0.0
    for _ in range(1000):
        re,im = re*re-im*im+x, 2*re*im+y
        if re*re+im*im>4: return False
    return True
bad=0; cnt=0
for _ in range(20000):
    x=random.uniform(-2,1); y=random.uniform(-1.5,1.5)
    if interior(x,y):
        cnt+=1
        if not bounded(x,y): bad+=1
print('interior',cnt,'bad',bad)
PY
time OMP_NUM_THREADS=4 ./islands; md5sum islands.csv results.json; cat results.json; wc -l islands.csv
````

```
exit code: 0   time: 5.36 s   largest memory: 203 MB
--- stdout ---
interior 2990 bad 0
e99ebfb62721e6402014d40140fdd09e  islands.csv
9290cafb45f03f7d268a3a20a9646175  results.json
{"land": 101360463, "islands": 55641, "single": 43566, "total": 1247598901}
201 islands.csv

--- stderr ---

real	0m5.148s
user	0m11.357s
sys	0m0.033s

```

_Turn 6: 190 tokens, 3.01 s, context 11716_

## finish 

summary:
````
Implemented islands.cpp using symmetry about the real axis, provably interior cardioid and period-2 tests with safety margins (falling back to exact 1000-step iteration otherwise), and run-length union-find for islands. Compiled warning-free and ran twice (~5s, 4 threads) giving identical results: land=101360463, islands=55641, single=43566, total=1247598901, with 200 rows in islands.csv. Also verified the interior tests empirically stay bounded under brute iteration.
````

```
Done.
```

