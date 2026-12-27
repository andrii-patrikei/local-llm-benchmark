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

_Turn 1: 5182 tokens, 87.06 s, context 7313_

Building a fast OpenMP Mandelbrot island counter — using symmetry, cardioid/bulb shortcuts, and run-based union-find for connectivity.

## write_file islands.cpp

text:
````
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>

struct Run {
    std::uint32_t left;
    std::uint32_t right;
};

struct RowRuns {
    std::vector<Run> runs;
};

static inline bool isLand(double x, double y) {
    // Sufficient interior tests, with a safety margin so that
    // floating-point rounding cannot make a point outside the
    // test region look inside. Points not accepted here fall
    // back to the exact 1000-step iteration.
    {
        const double u = x - 0.25;
        const double q = u * u + y * y;
        if (q * (q + u) < 0.25 * y * y - 1e-12) {
            return true; // main cardioid
        }
    }
    {
        const double dx = x + 1.0;
        if (dx * dx + y * y < 0.0625 - 1e-12) {
            return true; // period-2 disk
        }
    }
    double re = 0.0;
    double im = 0.0;
    for (int step = 0; step < 1000; ++step) {
        const double new_re = re * re - im * im + x;
        const double new_im = 2.0 * re * im + y;
        re = new_re;
        im = new_im;
        if (re * re + im * im > 4.0) {
            return false;
        }
    }
    return true;
}

static std::uint32_t findRoot(std::vector<std::uint32_t> &parent, std::uint32_t v) {
    std::uint32_t root = v;
    while (parent[root] != root) {
        root = parent[root];
    }
    while (parent[v] != root) {
        const std::uint32_t nxt = parent[v];
        parent[v] = root;
        v = nxt;
    }
    return root;
}

static void unite(std::vector<std::uint32_t> &parent, std::uint32_t a, std::uint32_t b) {
    std::uint32_t ra = findRoot(parent, a);
    std::uint32_t rb = findRoot(parent, b);
    if (ra != rb) {
        // Attach larger index under smaller for determinism.
        if (ra < rb) {
            parent[rb] = ra;
        } else {
            parent[ra] = rb;
        }
    }
}

struct Agg {
    std::uint64_t size = 0;
    std::uint32_t left = 0;
    std::uint32_t right = 0;
    std::uint32_t top = 0;
    std::uint32_t bottom = 0;
    bool seen = false;
};

int main() {
    const std::uint32_t cols = 20480;
    const std::uint32_t rows = 20481;
    const std::uint32_t halfRows = 10241; // rows 0..10240, y >= 0

    std::vector<RowRuns> half(halfRows);

#pragma omp parallel for schedule(static)
    for (std::uint32_t i = 0; i < halfRows; ++i) {
        const double y = static_cast<double>(10240 - static_cast<int>(i)) / 8192.0;
        std::vector<std::uint8_t> land(cols);
        double x = -2.0;
        const double stepX = 1.0 / 8192.0;
        for (std::uint32_t j = 0; j < cols; ++j) {
            land[j] = isLand(x, y) ? std::uint8_t(1) : std::uint8_t(0);
            x += stepX;
        }
        RowRuns rr;
        std::uint32_t j = 0;
        while (j < cols) {
            if (land[j]) {
                const std::uint32_t left = j;
                while (j < cols && land[j]) {
                    ++j;
                }
                rr.runs.push_back(Run{left, j - 1});
            } else {
                ++j;
            }
        }
        half[i] = std::move(rr);
    }

    // Build all rows, mirroring rows below the real axis.
    std::vector<RowRuns> all(rows);
    for (std::uint32_t i = 0; i < halfRows; ++i) {
        all[i] = half[i];
    }
    for (std::uint32_t i = halfRows; i < rows; ++i) {
        const std::uint32_t mirror = rows - 1 - i; // 20480 - i
        all[i] = half[mirror];
    }
    half.clear();
    half.shrink_to_fit();

    // Assign run ids row by row.
    std::vector<std::uint32_t> rowStart(rows + 1, 0);
    std::uint32_t totalRuns = 0;
    for (std::uint32_t i = 0; i < rows; ++i) {
        rowStart[i] = totalRuns;
        totalRuns += static_cast<std::uint32_t>(all[i].runs.size());
    }
    rowStart[rows] = totalRuns;

    std::vector<std::uint32_t> parent(totalRuns);
    for (std::uint32_t k = 0; k < totalRuns; ++k) {
        parent[k] = k;
    }

    // Union overlapping runs in consecutive rows.
    for (std::uint32_t i = 0; i + 1 < rows; ++i) {
        const std::vector<Run> &a = all[i].runs;
        const std::vector<Run> &b = all[i + 1].runs;
        std::size_t p = 0;
        std::size_t q = 0;
        while (p < a.size() && q < b.size()) {
            if (a[p].right < b[q].left) {
                ++p;
            } else if (b[q].right < a[p].left) {
                ++q;
            } else {
                // Overlap: at least one common column.
                unite(parent, rowStart[i] + static_cast<std::uint32_t>(p),
                      rowStart[i + 1] + static_cast<std::uint32_t>(q));
                if (a[p].right < b[q].right) {
                    ++p;
                } else {
                    ++q;
                }
            }
        }
    }

    std::vector<Agg> aggs(totalRuns);
    std::uint64_t land = 0;
    for (std::uint32_t i = 0; i < rows; ++i) {
        for (std::uint32_t k = 0; k < static_cast<std::uint32_t>(all[i].runs.size()); ++k) {
            const Run &r = all[i].runs[k];
            const std::uint64_t len = static_cast<std::uint64_t>(r.right) - r.left + 1;
            land += len;
            const std::uint32_t id = rowStart[i] + k;
            const std::uint32_t root = findRoot(parent, id);
            Agg &agg = aggs[root];
            if (!agg.seen) {
                agg.seen = true;
                agg.size = 0;
                agg.left = r.left;
                agg.right = r.right;
                agg.top = i;
                agg.bottom = i;
            }
            agg.size += len;
            if (r.left < agg.left) agg.left = r.left;
            if (r.right > agg.right) agg.right = r.right;
            if (i < agg.top) agg.top = i;
            if (i > agg.bottom) agg.bottom = i;
        }
    }

    std::vector<Agg> comps;
    comps.reserve(totalRuns);
    std::uint64_t single = 0;
    for (const Agg &agg : aggs) {
        if (agg.seen) {
            comps.push_back(agg);
            if (agg.size == 1) {
                ++single;
            }
        }
    }
    const std::uint64_t islands = comps.size();

    std::sort(comps.begin(), comps.end(), [](const Agg &a, const Agg &b) {
        if (a.size != b.size) return a.size > b.size;
        if (a.top != b.top) return a.top < b.top;
        if (a.left != b.left) return a.left < b.left;
        if (a.bottom != b.bottom) return a.bottom < b.bottom;
        return a.right < b.right;
    });

    {
        std::ofstream out("islands.csv");
        out << "size,left,right,top,bottom\n";
        const std::size_t take = std::min<std::size_t>(comps.size(), 200);
        for (std::size_t k = 0; k < take; ++k) {
            out << comps[k].size << ',' << comps[k].left << ',' << comps[k].right
                << ',' << comps[k].top << ',' << comps[k].bottom << '\n';
        }
    }
    {
        const std::uint64_t totalPoints = static_cast<std::uint64_t>(rows) * cols;
        const std::uint64_t water = totalPoints - land;
        std::ofstream out("results.json");
        out << "{\"land\": " << land << ", \"islands\": " << islands
            << ", \"single\": " << single << ", \"total\": " << water << "}\n";
    }
    return 0;
}

````

```
islands.cpp: 230 lines written.
```

_Turn 2: 121 tokens, 0.96 s, context 7463_

## run 

command:
````
g++ -O2 -std=c++17 -Wall -Wextra -fopenmp islands.cpp -o islands 2>&1; echo exit:$?; ls -lh islands; time OMP_NUM_THREADS=4 ./islands; echo exit:$?; cat results.json; head -20 islands.csv; wc -l islands.csv
````

```
exit code: 0   time: 5.24 s   largest memory: 108 MB
--- stdout ---
exit:0
-rwxrwxr-x 1 amtii amtii 27K Dec 25 13:19 islands
exit:0
{"land": 101360463, "islands": 55641, "single": 43566, "total": 318090417}
size,left,right,top,bottom
101233419,0,19806,2909,17571
6974,15031,15141,1723,1832
6974,15031,15141,18648,18757
2325,19292,19352,4929,5001
2325,19292,19352,15479,15551
1192,16008,16059,2136,2183
1192,16008,16059,18297,18344
930,19992,20034,7152,7197
930,19992,20034,13283,13328
831,6077,6111,7098,7138
831,6077,6111,13342,13382
761,6643,6681,7739,7777
761,6643,6681,12703,12741
679,12026,12064,4749,4785
679,12026,12064,15695,15731
557,15504,15537,2646,2679
557,15504,15537,17801,17834
471,11473,11503,4794,4822
471,11473,11503,15658,15686
201 islands.csv

--- stderr ---

real	0m4.840s
user	0m10.879s
sys	0m0.001s

```

_Turn 3: 1281 tokens, 22.85 s, context 9164_

First run finished suspiciously fast, so I'll independently verify the cardioid/disk shortcuts against plain 1000-step iteration on every point.

## write_file check.cpp

text:
````
#include <cstdio>
#include <cstdint>
static inline bool plain(double x,double y){
 double re=0,im=0;
 for(int s=0;s<1000;++s){double nr=re*re-im*im+x; double ni=2*re*im+y; re=nr; im=ni; if(re*re+im*im>4.0) return false;}
 return true;
}
static inline bool fast(double x,double y){
 {double u=x-0.25; double q=u*u+y*y; if(q*(q+u) < 0.25*y*y - 1e-12) return true;}
 {double dx=x+1.0; if(dx*dx+y*y < 0.0625 - 1e-12) return true;}
 double re=0,im=0;
 for(int s=0;s<1000;++s){double nr=re*re-im*im+x; double ni=2*re*im+y; re=nr; im=ni; if(re*re+im*im>4.0) return false;}
 return true;
}
int main(){
 long long mism=0, land=0;
 for(uint32_t i=0;i<10241;++i){
   double y=(double)(10240-(int)i)/8192.0;
   double x=-2.0;
   for(uint32_t j=0;j<20480;++j){
     bool a=plain(x,y); bool b=fast(x,y);
     if(a!=b){ ++mism; if(mism<10) printf("mismatch i=%u j=%u x=%g y=%g plain=%d fast=%d\n",i,j,x,y,(int)a,(int)b); }
     if(a) ++land;
     x+=1.0/8192.0;
   }
 }
 printf("mism=%lld land_half=%lld\n", mism, land);
 return 0;
}

````

```
check.cpp: 29 lines written.
```

_Turn 4: 75 tokens, 0.43 s, context 9267_

## run g++ -O2 -std=c++17 -Wall -Wextra -fopenmp check.cpp -o check && time OMP_NUM_THREADS=4 ./check

```
exit code: 0   time: 108.19 s   largest memory: 2 MB
--- stdout ---
mism=0 land_half=50689448

--- stderr ---

real	1m48.138s
user	1m48.134s
sys	0m0.000s

```

_Turn 5: 360 tokens, 6.47 s, context 9711_

No mismatches across all half-grid points. Now I'll rerun the exact test commands twice to confirm determinism and warning-free compilation.

## run 

command:
````
rm -f check check.cpp islands islands.csv results.json; g++ -O2 -std=c++17 -Wall -Wextra -fopenmp islands.cpp -o islands && time OMP_NUM_THREADS=4 ./islands && cat results.json && head -5 islands.csv && md5sum islands.csv results.json && ./islands && md5sum islands.csv results.json && cat results.json
````

```
exit code: 0   time: 10.1 s   largest memory: 108 MB
--- stdout ---
{"land": 101360463, "islands": 55641, "single": 43566, "total": 318090417}
size,left,right,top,bottom
101233419,0,19806,2909,17571
6974,15031,15141,1723,1832
6974,15031,15141,18648,18757
2325,19292,19352,4929,5001
e99ebfb62721e6402014d40140fdd09e  islands.csv
84bc389f2522ca0eca40a5fb50778e20  results.json
e99ebfb62721e6402014d40140fdd09e  islands.csv
84bc389f2522ca0eca40a5fb50778e20  results.json
{"land": 101360463, "islands": 55641, "single": 43566, "total": 318090417}

--- stderr ---

real	0m4.860s
user	0m10.897s
sys	0m0.004s

```

_Turn 6: 162 tokens, 1.61 s, context 10159_

## finish 

summary:
````
Implemented islands.cpp using OpenMP row computation, exact double iteration, safe cardioid/period-2 shortcuts, symmetry mirroring, and run-based union-find for 4-neighbour components. Verified shortcuts against plain 1000-step iteration for all half-grid points (0 mismatches) and reran the exact compile/run commands twice with identical outputs: land=101360463, islands=55641, single=43566, water=318090417.
````

```
Done.
```

