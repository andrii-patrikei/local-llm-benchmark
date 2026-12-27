# The task

# The task that he got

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


# The file that he has handed in

## islands.cpp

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

# What a comparison with other programs says

His results.json has {"land": 101360463, "islands": 55641, "single": 43566, "total": 318090417}, but 16 other programs of this task agree on {"land": 101360463, "islands": 55641, "single": 43566, "total": 2495175758}. The majority is usually right, but not always: work it out yourself. Do not write their numbers into his program.

# The work

_Turn 1: 1275 tokens, 20.58 s, context 5641_

Checking the handed-in program against the spec — its land/island counts look plausible, but the water total looks suspect. I'll verify the logic and fix it.

## run ls -la; wc -l islands.cpp; cat results.json 2>/dev/null; head -20 islands.csv 2>/dev/null

```
exit code: 1   time: 0.01 s
--- stdout ---
total 12
drwxrwxr-x 2 amtii amtii 4096 Dec 26 20:02 .
drwx------ 3 amtii amtii   60 Dec 26 20:03 ..
-rw-rw-r-- 1 amtii amtii 7152 Dec 26 20:02 islands.cpp
230 islands.cpp

```

_Turn 2: 710 tokens, 2.83 s, context 6458_

## edit_file islands.cpp

old:
````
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
````

new:
````
static inline int escapeCount(double x, double y) {
    // Sufficient interior tests, with a safety margin so that
    // floating-point rounding cannot make a point outside the
    // test region look inside. Points not accepted here fall
    // back to the exact 1000-step iteration. Returns 0 for land
    // and otherwise the escape step (1..1000).
    {
        const double u = x - 0.25;
        const double q = u * u + y * y;
        if (q * (q + u) < 0.25 * y * y - 1e-12) {
            return 0; // main cardioid
        }
    }
    {
        const double dx = x + 1.0;
        if (dx * dx + y * y < 0.0625 - 1e-12) {
            return 0; // period-2 disk
        }
    }
    double re = 0.0;
    double im = 0.0;
    for (int step = 1; step <= 1000; ++step) {
        const double new_re = re * re - im * im + x;
        const double new_im = 2.0 * re * im + y;
        re = new_re;
        im = new_im;
        if (re * re + im * im > 4.0) {
            return step;
        }
    }
    return 0;
}
````

```
islands.cpp: changed.
```

_Turn 3: 485 tokens, 1.79 s, context 6969_

## edit_file islands.cpp

old:
````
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
````

new:
````
    std::vector<RowRuns> half(halfRows);
    std::vector<std::uint64_t> rowEscape(halfRows, 0);

#pragma omp parallel for schedule(static)
    for (std::uint32_t i = 0; i < halfRows; ++i) {
        const double y = static_cast<double>(10240 - static_cast<int>(i)) / 8192.0;
        std::vector<std::uint8_t> land(cols);
        double x = -2.0;
        const double stepX = 1.0 / 8192.0;
        std::uint64_t escapeSum = 0;
        for (std::uint32_t j = 0; j < cols; ++j) {
            const int cnt = escapeCount(x, y);
            land[j] = cnt == 0 ? std::uint8_t(1) : std::uint8_t(0);
            if (cnt != 0) {
                escapeSum += static_cast<std::uint64_t>(cnt);
            }
            x += stepX;
        }
        rowEscape[i] = escapeSum;
````

```
islands.cpp: changed.
```

_Turn 4: 329 tokens, 1.56 s, context 7324_

## edit_file islands.cpp

old:
````
    {
        const std::uint64_t totalPoints = static_cast<std::uint64_t>(rows) * cols;
        const std::uint64_t water = totalPoints - land;
        std::ofstream out("results.json");
        out << "{\"land\": " << land << ", \"islands\": " << islands
            << ", \"single\": " << single << ", \"total\": " << water << "}\n";
    }
````

new:
````
    {
        // Escape counts are symmetric in y (conjugation), so rows
        // below the real axis have the same escape sums as their
        // mirror rows above it; the real-axis row is counted once.
        std::uint64_t total = 0;
        for (std::uint32_t i = 0; i + 1 < halfRows; ++i) {
            total += 2 * rowEscape[i];
        }
        total += rowEscape[halfRows - 1];
        std::ofstream out("results.json");
        out << "{\"land\": " << land << ", \"islands\": " << islands
            << ", \"single\": " << single << ", \"total\": " << total << "}\n";
    }
````

```
islands.cpp: changed.
```

_Turn 5: 105 tokens, 0.58 s, context 7455_

## run 

command:
````
time g++ -O2 -std=c++17 -Wall -Wextra -fopenmp islands.cpp -o islands && time OMP_NUM_THREADS=4 ./islands && cat results.json && head -5 islands.csv && wc -l islands.csv
````

```
exit code: 0   time: 5.58 s   largest memory: 108 MB
--- stdout ---
{"land": 101360463, "islands": 55641, "single": 43566, "total": 2495175758}
size,left,right,top,bottom
101233419,0,19806,2909,17571
6974,15031,15141,1723,1832
6974,15031,15141,18648,18757
2325,19292,19352,4929,5001
201 islands.csv

--- stderr ---

real	0m0.406s
user	0m0.375s
sys	0m0.031s

real	0m5.160s
user	0m11.543s
sys	0m0.005s

```

_Turn 6: 108 tokens, 1.13 s, context 7768_

The repaired program now produces the expected total. I'll run it once more to confirm determinism.

## run OMP_NUM_THREADS=4 ./islands && cat results.json && md5sum islands.csv results.json

```
exit code: 0   time: 5.16 s   largest memory: 3 MB
--- stdout ---
{"land": 101360463, "islands": 55641, "single": 43566, "total": 2495175758}
e99ebfb62721e6402014d40140fdd09e  islands.csv
65625bcdd381b344459c37fd8e9ee6c2  results.json

```

_Turn 7: 225 tokens, 10.53 s, context 8109_

## finish wrong

mistakes:
````
Task requires results.json "total" to be the sum of escape counts (steps 1..1000) over all water points. His program computed total as totalPoints - land, i.e. the number of water points (318090417), discarding escape counts. Fixed by changing isLand to escapeCount returning 0 for land / the escape step otherwise, accumulating per-row escape sums for the upper half (including real axis), and doubling the mirrored rows below the axis (symmetric under y -> -y). After repair it outputs total 2495175758 with unchanged land/islands/single, no warnings, ~5s.
````

```
Done.
```

