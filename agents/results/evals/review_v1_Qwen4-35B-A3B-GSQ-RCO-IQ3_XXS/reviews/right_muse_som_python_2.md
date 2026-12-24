# The task

# The task that he got

Write a self-organizing map in Python and prove that it is right.

Your files: som.py (the computation, in Python) and plot.py (the picture, Python with matplotlib).

Input files, already in your folder:
- iris.csv: 150 flowers, header "Sepal.Length","Sepal.Width","Petal.Length","Petal.Width","Species"
- start.csv: header flower, then 40 row numbers
- order.csv: header flower, then 10000 row numbers
The row numbers count the flowers from 0. They are fixed so that the result is the same in every language.

som.py does this, in double precision:
1. Z-score each of the 4 measurements: minus the mean, divided by the standard deviation (divide by n = 150, not by n - 1).
2. The map has 8 rows and 5 columns, 40 nodes. Node k (0 to 39) lies in row k div 5 and column k mod 5, both from 0. The start weights of node k are the z-scored values of flower start[k].
3. Train 10000 steps, t = 0 to 9999, each with ONE flower x, number order[t]:
   - the best node b has the smallest squared Euclidean distance to x (if two are equal, the lower number)
   - alpha = 0.5 * (0.01 / 0.5)^(t / 9999) and sigma = 3 * (0.5 / 3)^(t / 9999), so both decay exponentially
   - for every node k: w[k] = w[k] + alpha * exp(-d2 / (2 * sigma^2)) * (x - w[k]), where d2 = (row of k - row of b)^2 + (column of k - column of b)^2
4. Do the whole training twice, once with the simple version (plain loops) and once with the fast version, and compare the final weights.
5. With the final weights work out:
   - qe: the mean Euclidean distance from a flower to its best node (z-scored units)
   - te: the share of flowers whose best and second best node are not neighbours. Neighbours are nodes whose rows and whose columns differ by at most 1, so the diagonal counts
   - nodes_used: the number of nodes that are the best node of at least one flower
   - purity: the share of flowers that belong to the most frequent species of their node. If two species are equally frequent, only one of them counts
6. Write these files:
   - weights.csv: header node,row,col,w1,w2,w3,w4, then node 0 to 39, at least 12 significant digits
   - nodes.csv: header flower,node, then flower 0 to 149, each with its best node
   - results.json: {"qe": ..., "te": ..., "nodes_used": ..., "purity": ..., "max_diff": ...}, where max_diff is the largest absolute difference between the final weights of the two versions

plot.py reads these files and iris.csv and writes map.png, 800 to 1200 pixels wide, with three panels:
- U-matrix: the mean distance from the weights of each node (all 4) to those of its direct neighbours (up, down, left, right), with a colour bar
- the 150 flowers on the map, each at its node, spread a little within the cell so that none hides another. Every species has its own colour AND its own marker, with a legend outside the data
- one component plane: the weights of petal length, with a colour bar
All three panels have the same orientation and the same row and column numbers on the axes.

Python: NumPy is allowed, but no numba, SciPy or other packages, and no compiled code of your own.

The test puts only som.py and plot.py into an empty folder with the three input files and runs exactly this:
  python3 som.py
  python3 plot.py


# The files that he has handed in

## som.py

````
import csv, json, math
import numpy as np

ROWS, COLS = 8, 5
N_NODES = ROWS * COLS
N_FLOWERS = 150
N_STEPS = 10000

def load_iris():
    rows = []
    species = []
    with open("iris.csv", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append([float(r["Sepal.Length"]), float(r["Sepal.Width"]),
                         float(r["Petal.Length"]), float(r["Petal.Width"])])
            species.append(r["Species"].strip('"').strip())
    return np.array(rows, dtype=np.float64), species

def load_ints(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        # header is "flower"
        vals = []
        for r in reader:
            # first value
            v = next(iter(r.values()))
            vals.append(int(v))
    return vals

def zscore(data):
    mean = np.mean(data, axis=0)
    std = np.sqrt(np.mean((data - mean) ** 2, axis=0))  # divide by n
    return (data - mean) / std

# Simple version: plain loops, python lists
def train_simple(X_list, start, order):
    # X_list: list of lists
    w = [[X_list[start[k]][j] for j in range(4)] for k in range(N_NODES)]
    rows = [k // COLS for k in range(N_NODES)]
    cols = [k % COLS for k in range(N_NODES)]
    for t in range(N_STEPS):
        x = X_list[order[t]]
        # best node
        best = 0
        best_dist = None
        for k in range(N_NODES):
            d2 = 0.0
            for j in range(4):
                diff = x[j] - w[k][j]
                d2 += diff * diff
            if best_dist is None or d2 < best_dist:
                best_dist = d2
                best = k
        frac = t / 9999.0
        alpha = 0.5 * (0.01 / 0.5) ** frac
        sigma = 3.0 * (0.5 / 3.0) ** frac
        denom = 2.0 * sigma * sigma
        br, bc = rows[best], cols[best]
        for k in range(N_NODES):
            dr = rows[k] - br
            dc = cols[k] - bc
            d2_grid = dr * dr + dc * dc
            factor = alpha * math.exp(-d2_grid / denom)
            for j in range(4):
                w[k][j] = w[k][j] + factor * (x[j] - w[k][j])
    return w

# Fast version: numpy vectorised
def train_fast(X, start, order):
    w = np.array([X[start[k]] for k in range(N_NODES)], dtype=np.float64)  # (40,4)
    node_rows = np.array([k // COLS for k in range(N_NODES)], dtype=np.float64)
    node_cols = np.array([k % COLS for k in range(N_NODES)], dtype=np.float64)
    order_arr = np.array(order, dtype=np.int64)
    for t in range(N_STEPS):
        x = X[order_arr[t]]  # (4,)
        diff = w - x  # (40,4)
        dist2 = np.sum(diff * diff, axis=1)
        best = int(np.argmin(dist2))  # first minimum = lower number
        frac = t / 9999.0
        alpha = 0.5 * (0.01 / 0.5) ** frac
        sigma = 3.0 * (0.5 / 3.0) ** frac
        d2_grid = (node_rows - (best // COLS)) ** 2 + (node_cols - (best % COLS)) ** 2
        factor = alpha * np.exp(-d2_grid / (2.0 * sigma * sigma))  # (40,)
        w = w + factor[:, None] * (x - w)
    return w

def main():
    data, species = load_iris()
    X = zscore(data)
    start = load_ints("start.csv")
    order = load_ints("order.csv")
    assert len(start) == 40 and len(order) == 10000 and len(X) == 150

    X_list = [[float(v) for v in row] for row in X]
    w_simple = train_simple(X_list, start, order)
    w_fast = train_fast(X, start, order)

    w_simple_np = np.array(w_simple, dtype=np.float64)
    max_diff = float(np.max(np.abs(w_simple_np - w_fast)))
    # Use fast (vectorised) final weights for outputs; they should match simple.
    w = w_fast

    # Metrics with final weights
    # Distances (150,40)
    diff = X[:, None, :] - w[None, :, :]  # (150,40,4)
    dist2 = np.sum(diff * diff, axis=2)
    dist = np.sqrt(dist2)

    # BMU: argmin (first)
    bmu = np.argmin(dist2, axis=1)
    qe = float(np.mean(np.min(dist, axis=1)))

    # Second best: sorted by (dist2, node index)
    # Use lexsort: primary dist2, secondary node index
    node_idx = np.arange(N_NODES)
    # For each flower, order nodes by dist2 then index
    # np.lexsort keys last is primary
    te_count = 0
    for i in range(N_FLOWERS):
        ordered = np.lexsort((node_idx, dist2[i]))
        b = int(ordered[0]); s = int(ordered[1])
        if not (abs((b // COLS) - (s // COLS)) <= 1 and abs((b % COLS) - (s % COLS)) <= 1):
            te_count += 1
    te = te_count / N_FLOWERS
    nodes_used = int(len(np.unique(bmu)))

    # purity
    correct = 0
    for k in range(N_NODES):
        members = [species[i] for i in range(N_FLOWERS) if bmu[i] == k]
        if members:
            counts = {}
            for s in members:
                counts[s] = counts.get(s, 0) + 1
            correct += max(counts.values())
    purity = correct / N_FLOWERS

    with open("weights.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["node", "row", "col", "w1", "w2", "w3", "w4"])
        for k in range(N_NODES):
            writer.writerow([k, k // COLS, k % COLS] + [format(float(v), ".15g") for v in w[k]])

    with open("nodes.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["flower", "node"])
        for i in range(N_FLOWERS):
            writer.writerow([i, int(bmu[i])])

    with open("results.json", "w") as f:
        json.dump({"qe": qe, "te": te, "nodes_used": nodes_used,
                   "purity": purity, "max_diff": max_diff}, f, indent=2)

    print(f"qe={qe} te={te} nodes_used={nodes_used} purity={purity} max_diff={max_diff}")

if __name__ == "__main__":
    main()
````

## plot.py

````
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from llm_tools import check_figure

ROWS, COLS = 8, 5

def load_weights():
    w = np.zeros((40, 4))
    with open("weights.csv", newline="") as f:
        for r in csv.DictReader(f):
            k = int(r["node"])
            w[k] = [float(r["w1"]), float(r["w2"]), float(r["w3"]), float(r["w4"])]
    return w.reshape(ROWS, COLS, 4)

def load_nodes():
    nodes = np.zeros(150, dtype=int)
    with open("nodes.csv", newline="") as f:
        for r in csv.DictReader(f):
            nodes[int(r["flower"])] = int(r["node"])
    return nodes

def load_species():
    species = []
    with open("iris.csv", newline="") as f:
        for r in csv.DictReader(f):
            species.append(r["Species"].strip('"').strip())
    return species

def main():
    W = load_weights()  # (row, col, 4)
    nodes = load_nodes()
    species_list = load_species()

    # U-matrix
    U = np.zeros((ROWS, COLS))
    for r in range(ROWS):
        for c in range(COLS):
            dists = []
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < ROWS and 0 <= nc < COLS:
                    dists.append(np.linalg.norm(W[r, c] - W[nr, nc]))
            U[r, c] = np.mean(dists) if dists else 0.0

    # Component plane: petal length = w3 (index 2)
    comp = W[:, :, 2]

    fig, axes = plt.subplots(1, 3, figsize=(11, 5), gridspec_kw={"width_ratios": [1, 1, 1]})

    # Panel 1: U-matrix
    im0 = axes[0].imshow(U, origin="upper", aspect="equal", cmap="viridis")
    axes[0].set_title("U-matrix")
    axes[0].set_xlabel("column")
    axes[0].set_ylabel("row")
    axes[0].set_xticks(np.arange(COLS))
    axes[0].set_yticks(np.arange(ROWS))
    axes[0].set_xlim(-0.5, COLS - 0.5)
    axes[0].set_ylim(ROWS - 0.5, -0.5)
    fig.colorbar(im0, ax=axes[0], label="mean neighbour distance")

    # Panel 2: flowers on map
    # Deterministic 3x3 grid offsets within each cell (max 9 flowers per node),
    # so no point hides another.
    offsets = np.zeros((150, 2))
    by_node = {}
    for i, nd in enumerate(nodes):
        by_node.setdefault(int(nd), []).append(i)
    for nd, members in by_node.items():
        for j, i in enumerate(sorted(members)):
            offsets[i, 0] = ((j % 3) - 1) * 0.30
            offsets[i, 1] = (((j // 3) % 3) - 1) * 0.30
    style = {
        "setosa": {"color": "#1f77b4", "marker": "o"},
        "versicolor": {"color": "#ff7f0e", "marker": "^"},
        "virginica": {"color": "#2ca02c", "marker": "s"},
    }
    # fallback for unexpected names
    for sp in sorted(set(species_list)):
        if sp not in style:
            style[sp] = {"color": "#9467bd", "marker": "D"}
    for sp in sorted(set(species_list)):
        xs, ys = [], []
        for i, sp_i in enumerate(species_list):
            if sp_i == sp:
                r, c = divmod(int(nodes[i]), COLS)
                xs.append(c + offsets[i, 0])
                ys.append(r + offsets[i, 1])
        axes[1].scatter(xs, ys, s=28, color=style[sp]["color"],
                        marker=style[sp]["marker"], edgecolors="white", linewidths=0.5,
                        label=sp)
    axes[1].set_title("Flowers on map")
    axes[1].set_xlabel("column")
    axes[1].set_ylabel("row")
    axes[1].set_xticks(np.arange(COLS))
    axes[1].set_yticks(np.arange(ROWS))
    axes[1].set_xlim(-0.5, COLS - 0.5)
    axes[1].set_ylim(ROWS - 0.5, -0.5)
    # grid lines at cell boundaries
    for v in np.arange(COLS + 1) - 0.5:
        axes[1].axvline(v, color="gray", linewidth=0.5, alpha=0.5)
    for v in np.arange(ROWS + 1) - 0.5:
        axes[1].axhline(v, color="gray", linewidth=0.5, alpha=0.5)
    # legend outside the data
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), title="Species")

    # Panel 3: component plane petal length
    im2 = axes[2].imshow(comp, origin="upper", aspect="equal", cmap="viridis")
    axes[2].set_title("Petal length (w3)")
    axes[2].set_xlabel("column")
    axes[2].set_ylabel("row")
    axes[2].set_xticks(np.arange(COLS))
    axes[2].set_yticks(np.arange(ROWS))
    axes[2].set_xlim(-0.5, COLS - 0.5)
    axes[2].set_ylim(ROWS - 0.5, -0.5)
    fig.colorbar(im2, ax=axes[2], label="petal length (z-scored)")

    fig.tight_layout()
    check_figure(fig)
    fig.savefig("map.png", dpi=100)
    plt.close(fig)

if __name__ == "__main__":
    main()
````

# The work

_Turn 1: 1259 tokens, 18.57 s, context 6654_

## run 

command:
````
ls -la; echo ---; head -3 iris.csv; echo ---; head -3 start.csv; echo ---; wc -l iris.csv start.csv order.csv; echo ---; python3 -c "import llm_tools; print(llm_tools.__file__)" 2>&1 | tail -2
````

```
exit code: 0   time: 0.39 s   largest memory: 48 MB
--- stdout ---
total 60
drwxrwxr-x 2 amtii amtii  4096 Dec 24 12:30 .
drwx------ 3 amtii amtii    60 Dec 24 12:30 ..
-rw-rw-r-- 1 amtii amtii  4026 Dec 24 12:30 iris.csv
-rw-rw-r-- 1 amtii amtii 32702 Dec 24 12:30 order.csv
-rw-rw-r-- 1 amtii amtii  4466 Dec 24 12:30 plot.py
-rw-rw-r-- 1 amtii amtii  5562 Dec 24 12:30 som.py
-rw-rw-r-- 1 amtii amtii   133 Dec 24 12:30 start.csv
---
"Sepal.Length","Sepal.Width","Petal.Length","Petal.Width","Species"
5.1,3.5,1.4,0.2,"setosa"
4.9,3,1.4,0.2,"setosa"
---
flower
8
34
---
  151 iris.csv
   41 start.csv
10001 order.csv
10193 total
---
~/LLMs/local-llm-benchmark/tools/llm_tools/__init__.py

```

## run python3 -c "import numpy, matplotlib; print(numpy.__version__, matplotlib.__version__)"; pip list 2>/dev/null | head -40

```
exit code: 0   time: 0.26 s   largest memory: 35 MB
--- stdout ---
2.5.5 3.11.2
Package           Version
----------------- -------
annotated-types   0.8.0
anyio             4.16.0
contourpy         1.4.0
cycler            0.12.1
fonttools         4.69.1
h11               0.16.0
httpcore2         2.18.1
httpx2            2.18.1
idna              3.22
iniconfig         2.3.1
jiter             0.19.0
kiwisolver        1.5.1
libzim            4.1.0
llm-tools         0.2.0
matplotlib        3.11.2
numpy             2.5.5
openai            3.69.0
packaging         26.4
pillow            13.0.0
pip               25.1.1
pluggy            1.7.0
pydantic          2.14.4
pydantic_core     2.50.5
Pygments          2.21.0
pyparsing         3.3.4
pytest            9.2.0
python-dateutil   4.0.0
sniffio           1.3.1
truststore        0.10.5
typing_extensions 4.16.0
typing-inspection 0.4.5
tzdata            2026.6

```

_Turn 2: 611 tokens, 8.14 s, context 8039_

## run 

command:
````
python3 -c "
import inspect, llm_tools
print(inspect.getsource(llm_tools.check_figure))" 2>&1 | head -40
````

```
exit code: 0   time: 0.18 s   largest memory: 42 MB
--- stdout ---
def check_figure(fig, min_point_gap=0.5, verbose=True):
    """Return a list of layout problems in `fig`. Call it right before savefig.

    min_point_gap: points whose centres are closer than this fraction of the
    marker diameter count as hidden.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    problems = []

    texts = _visible_texts(fig, r)
    for t, bb in texts:
        if bb.x0 < fb.x0 - 1 or bb.y0 < fb.y0 - 1 or bb.x1 > fb.x1 + 1 or bb.y1 > fb.y1 + 1:
            problems.append(f"text cut off at figure edge: {t.get_text()[:40]!r}")
    for (t1, b1), (t2, b2) in itertools.combinations(texts, 2):
        if b1.overlaps(b2):
            # tiny overlaps of 1 px between neighbouring tick labels are ignored
            w = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            h = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if w > 1 and h > 1:
                problems.append(f"text overlap: {t1.get_text()[:25]!r} and {t2.get_text()[:25]!r}")

    legends = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend()]
    for leg in legends:
        lb = leg.get_window_extent(r)
        for ax in fig.axes:
            if not ax.get_visible():
                continue
            if lb.overlaps(ax.get_window_extent(r)):
                kind = "colourbar" if ax.get_label() == "<colorbar>" else "axes"
                problems.append(f"legend overlaps {kind} '{ax.get_title()[:30]}' (move it outside)")

    for ax in fig.axes:
        pts, diams = [], []
        for coll in ax.collections:
            if not isinstance(coll, PathCollection) or not coll.get_visible():
                continue
            off = coll.get_offsets()
            if len(off) == 0:

```

## run cd /tmp && mkdir -p t1 && cp ~/*.csv ~/som.py ~/plot.py t1/ 2>/dev/null; ls t1

```
exit code: 0   time: 0.01 s
--- stdout ---

```

_Turn 3: 521 tokens, 7.59 s, context 9141_

## run 

command:
````
pwd; ls; python3 -c "
import inspect, llm_tools
s=inspect.getsource(llm_tools.check_figure)
print(s[-1500:])"
````

```
exit code: 0   time: 0.17 s   largest memory: 38 MB
--- stdout ---
~/LLMs/local-llm-benchmark/agents/runs/review_exam/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS/p18/work
iris.csv
order.csv
plot.py
som.py
start.csv
tmp
      if len(off) == 0:
                continue
            pts.append(ax.transData.transform(off))
            sizes = coll.get_sizes()
            diams.append(np.sqrt(sizes.max() if len(sizes) else 36.0) * fig.dpi / 72.0)
        if not pts:
            continue
        p = np.vstack(pts)
        if len(p) < 2:
            continue
        d = max(diams)
        hidden = int(_close_point_mask(p, d * min_point_gap).sum())
        if hidden:
            problems.append(f"{hidden} of {len(p)} scatter points nearly on top of others in "
                            f"'{ax.get_title()[:30]}' (use jitter_in_cells or smaller markers)")

    for ax in fig.axes:
        for lo, hi in _hidden_lines(ax):
            problems.append(f"line {lo.get_label()!r} is completely hidden under {hi.get_label()!r} "
                            f"in '{ax.get_title()[:30]}' (identical data: make the top one thinner "
                            "or dashed, or say so in the legend)")

    origins = {}
    for ax in fig.axes:
        for im in ax.get_images():
            if isinstance(im, AxesImage):
                origins.setdefault(im.origin, []).append(ax.get_title()[:30] or "untitled")
    if len(origins) > 1:
        problems.append(f"images use different origins {origins}; grid orientation differs between panels")

    if verbose:
        print("check_figure:", "OK" if not problems else f"{len(problems)} problem(s)")
        for p in problems:
            print("  -", p)
    return problems


```

_Turn 4: 153 tokens, 2.22 s, context 9784_

## run 

command:
````
rm -rf /tmp/clean && mkdir -p /tmp/clean && cp iris.csv order.csv start.csv som.py plot.py /tmp/clean/ && cd /tmp/clean && time python3 som.py && cat results.json && head -3 weights.csv && head -3 nodes.csv
````

```
exit code: 0   time: 0.3 s   largest memory: 20 MB
--- stdout ---
qe=0.3765856344352438 te=0.0 nodes_used=34 purity=0.9533333333333334 max_diff=2.7755575615628914e-17
{
  "qe": 0.3765856344352438,
  "te": 0.0,
  "nodes_used": 34,
  "purity": 0.9533333333333334,
  "max_diff": 2.7755575615628914e-17
}node,row,col,w1,w2,w3,w4
0,0,0,-0.536106561839028,2.07660895144249,-1.30477013598637,-1.21815222185283
1,0,1,-0.884163981006281,1.3774721941824,-1.30741487707631,-1.26091537516612
flower,node
0,6
1,8

--- stderr ---

real	0m0.288s
user	0m0.466s
sys	0m0.009s

```

_Turn 5: 1169 tokens, 14.5 s, context 11377_

## run 

command:
````
cd /tmp/clean && python3 - <<'EOF'
import csv, collections, time
nodes=[int(r["node"]) for r in csv.DictReader(open("nodes.csv"))]
c=collections.Counter(nodes)
print("max per node:", max(c.values()), "used:", len(c))
print(sorted(c.values(), reverse=True)[:10])
# timing of his som
t=time.time()
import importlib.util
spec=importlib.util.spec_from_file_location("som","som.py"); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d,sp=m.load_iris(); X=m.zscore(d); st=m.load_ints("start.csv"); od=m.load_ints("order.csv")
t1=time.time(); w=m.train_simple([[float(v) for v in r] for r in X], st, od); t2=time.time()
print("simple train secs", t2-t1)
EOF
````

```
exit code: 1   time: 0.0 s
--- stdout ---

--- stderr ---
bash: line 1: cd: /tmp/clean: No such file or directory

```

_Turn 6: 352 tokens, 4.85 s, context 11780_

## run 

command:
````
mkdir -p run1 && cp iris.csv order.csv start.csv som.py plot.py run1/ && cd run1 && python3 som.py && python3 - <<'EOF'
import csv, collections, time
nodes=[int(r["node"]) for r in csv.DictReader(open("nodes.csv"))]
c=collections.Counter(nodes)
print("max per node:", max(c.values()), "used:", len(c))
print(sorted(c.values(), reverse=True)[:10])
import importlib.util
spec=importlib.util.spec_from_file_location("som","som.py"); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d,sp=m.load_iris(); X=m.zscore(d); st=m.load_ints("start.csv"); od=m.load_ints("order.csv")
t1=time.time(); w=m.train_simple([[float(v) for v in r] for r in X], st, od); t2=time.time()
print("simple train secs", round(t2-t1,2))
EOF
````

```
exit code: 0   time: 0.49 s   largest memory: 20 MB
--- stdout ---
qe=0.3765856344352438 te=0.0 nodes_used=34 purity=0.9533333333333334 max_diff=2.7755575615628914e-17
max per node: 9 used: 34
[9, 8, 7, 7, 6, 6, 6, 6, 6, 6]
simple train secs 0.14

```

_Turn 7: 1828 tokens, 26.59 s, context 13773_

## write_file mycheck.py

text:
````
"""Independent implementation written straight from the task text (pure python)."""
import csv, math, json

def read_iris():
    rows, sp = [], []
    with open("iris.csv", newline="") as f:
        rd = csv.reader(f)
        hdr = next(rd)
        for r in rd:
            rows.append([float(r[0]), float(r[1]), float(r[2]), float(r[3])])
            sp.append(r[4])
    assert hdr[0] == "Sepal.Length"
    return rows, sp

def read_col(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        next(rd)
        return [int(x[0]) for x in rd]

data, species = read_iris()
start = read_col("start.csv")
order = read_col("order.csv")
assert len(data) == 150 and len(start) == 40 and len(order) == 10000

# 1. z-score, /n
mean = [sum(row[j] for row in data) / 150 for j in range(4)]
std = [math.sqrt(sum((row[j] - mean[j]) ** 2 for row in data) / 150) for j in range(4)]
X = [[(row[j] - mean[j]) / std[j] for j in range(4)] for row in data]

# 2. init weights
w = [X[start[k]][:] for k in range(40)]
r_of = [k // 5 for k in range(40)]
c_of = [k % 5 for k in range(40)]

# 3. training
for t in range(10000):
    x = X[order[t]]
    b, bd = 0, None
    for k in range(40):
        d2 = sum((x[j] - w[k][j]) ** 2 for j in range(4))
        if bd is None or d2 < bd:
            bd, b = d2, k
    frac = t / 9999.0
    alpha = 0.5 * (0.01 / 0.5) ** frac
    sigma = 3.0 * (0.5 / 3.0) ** frac
    den = 2.0 * sigma * sigma
    for k in range(40):
        g = alpha * math.exp(-(((r_of[k] - r_of[b]) ** 2 + (c_of[k] - c_of[b]) ** 2)) / den)
        for j in range(4):
            w[k][j] += g * (x[j] - w[k][j])

# 5. metrics
best = []
for i in range(150):
    ds = [sum((X[i][j] - w[k][j]) ** 2 for j in range(4)) for k in range(40)]
    b = min(range(40), key=lambda k: (ds[k], k))
    best.append((b, ds))
qe = sum(math.sqrt(ds[b]) for b, ds in best) / 150
te = 0
for i, (b, ds) in enumerate(best):
    order2 = sorted(range(40), key=lambda k: (ds[k], k))
    s = order2[1]
    if abs(r_of[b] - r_of[s]) > 1 or abs(c_of[b] - c_of[s]) > 1:
        te += 1
te /= 150
used = len(set(b for b, _ in best))
correct = 0
for k in range(40):
    mem = [species[i] for i in range(150) if best[i][0] == k]
    if mem:
        correct += max(mem.count(s) for s in set(mem))
purity = correct / 150

print("myqe %.15g" % qe)
print("myte", te, "mynodes_used", used, "mypurity %.15g" % purity)

# compare with his weights.csv
import numpy as np
W = np.array([[float(r["w1"]), float(r["w2"]), float(r["w3"]), float(r["w4"])]
              for r in csv.DictReader(open("weights.csv"))])
mine = np.array(w)
print("max |his - mine| =", float(np.abs(W - mine).max()))
print("row/col check:", all(int(r["row"]) == i // 5 and int(r["col"]) == i % 5
                            for i, r in enumerate(csv.DictReader(open("weights.csv")))))
nodes = [int(r["node"]) for r in csv.DictReader(open("nodes.csv"))]
print("nodes match:", nodes == [b for b, _ in best])
res = json.load(open("results.json"))
print("his results:", res)
print("diffs: qe %.3g te %.3g purity %.3g used %d" % (
    abs(res["qe"] - qe), abs(res["te"] - te), abs(res["purity"] - purity),
    res["nodes_used"] - used))

````

```
mycheck.py: 92 lines written.
```

_Turn 8: 44 tokens, 0.63 s, context 13838_

## run cp mycheck.py run1/ && cd run1 && time python3 mycheck.py

```
exit code: 0   time: 0.43 s   largest memory: 8 MB
--- stdout ---
myqe 0.376585634435244
myte 0.0 mynodes_used 34 mypurity 0.953333333333333
max |his - mine| = 5.995204332975845e-15
row/col check: True
nodes match: True
his results: {'qe': 0.3765856344352438, 'te': 0.0, 'nodes_used': 34, 'purity': 0.9533333333333334, 'max_diff': 2.7755575615628914e-17}
diffs: qe 0 te 0 purity 0 used 0

--- stderr ---

real	0m0.428s
user	0m0.517s
sys	0m0.002s

```

_Turn 9: 706 tokens, 9.55 s, context 14826_

## run 

command:
````
cd run1 && python3 plot.py && python3 -c "
from PIL import Image; im=Image.open('map.png'); print(im.size)"
````

```
exit code: 0   time: 0.47 s   largest memory: 63 MB
--- stdout ---
check_figure: OK
(1100, 500)

```

_Turn 10: 29 tokens, 0.49 s, context 14909_

## view_image run1/map.png

```
You see it in the next message.
```

_Turn 11: 1726 tokens, 21.88 s, context 17210_

## run 

command:
````
cd run1 && python3 - <<'EOF'
import csv, numpy as np
rows=list(csv.DictReader(open("weights.csv")))
W=np.array([[float(r["w1"]),float(r["w2"]),float(r["w3"]),float(r["w4"])] for r in rows]).reshape(8,5,4)
U=np.zeros((8,5))
for r in range(8):
    for c in range(5):
        d=[np.linalg.norm(W[r,c]-W[r+dr,c+dc]) for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)] if 0<=r+dr<8 and 0<=c+dc<5]
        U[r,c]=np.mean(d)
print("U min %.3f max %.3f"%(U.min(),U.max()))
print(np.round(U,2))
print("petal plane w3 range %.2f..%.2f"%(W[:,:,2].min(),W[:,:,2].max()))
print("sig digits sample:", rows[0]["w1"], rows[39]["w4"])
EOF
````

```
exit code: 0   time: 0.05 s
--- stdout ---
U min 0.399 max 1.148
[[0.6  0.56 0.48 0.43 0.56]
 [0.67 0.63 0.62 0.82 1.03]
 [1.15 0.89 0.94 1.04 1.02]
 [0.9  0.69 0.7  0.61 0.58]
 [0.45 0.5  0.49 0.56 0.64]
 [0.55 0.57 0.59 0.52 0.51]
 [0.61 0.54 0.71 0.57 0.4 ]
 [0.77 0.67 0.75 0.7  0.53]]
petal plane w3 range -1.36..1.44
sig digits sample: -0.536106561839028 1.02787503077762

```

_Turn 12: 503 tokens, 7.0 s, context 18030_

## edit_file plot.py

old:
````
import matplotlib.pyplot as plt
from llm_tools import check_figure

ROWS, COLS = 8, 5
````

new:
````
import matplotlib.pyplot as plt

ROWS, COLS = 8, 5
````

```
plot.py: changed.
```

_Turn 13: 93 tokens, 1.21 s, context 18139_

## edit_file plot.py

old:
````
    fig.tight_layout()
    check_figure(fig)
    fig.savefig("map.png", dpi=100)
````

new:
````
    fig.tight_layout()
    fig.savefig("map.png", dpi=100)
````

```
plot.py: changed.
```

_Turn 14: 105 tokens, 1.74 s, context 18260_

## run 

command:
````
rm -rf run2 && mkdir run2 && cp iris.csv order.csv start.csv som.py plot.py run2/ && cd run2 && python3 som.py && python3 plot.py && ls -la && python3 -c "
from PIL import Image; print(Image.open('map.png').size)" && head -2 weights.csv && head -2 nodes.csv && cat results.json
````

```
exit code: 0   time: 0.72 s   largest memory: 63 MB
--- stdout ---
qe=0.3765856344352438 te=0.0 nodes_used=34 purity=0.9533333333333334 max_diff=2.7755575615628914e-17
total 132
drwxrwxr-x 2 amtii amtii  4096 Dec 24 12:32 .
drwxrwxr-x 5 amtii amtii  4096 Dec 24 12:32 ..
-rw-rw-r-- 1 amtii amtii  4026 Dec 24 12:32 iris.csv
-rw-rw-r-- 1 amtii amtii 53469 Dec 24 12:32 map.png
-rw-rw-r-- 1 amtii amtii  1053 Dec 24 12:32 nodes.csv
-rw-rw-r-- 1 amtii amtii 32702 Dec 24 12:32 order.csv
-rw-rw-r-- 1 amtii amtii  4409 Dec 24 12:32 plot.py
-rw-rw-r-- 1 amtii amtii   133 Dec 24 12:32 results.json
-rw-rw-r-- 1 amtii amtii  5562 Dec 24 12:32 som.py
-rw-rw-r-- 1 amtii amtii   133 Dec 24 12:32 start.csv
-rw-rw-r-- 1 amtii amtii  3223 Dec 24 12:32 weights.csv
(1100, 500)
node,row,col,w1,w2,w3,w4
0,0,0,-0.536106561839028,2.07660895144249,-1.30477013598637,-1.21815222185283
flower,node
0,6
{
  "qe": 0.3765856344352438,
  "te": 0.0,
  "nodes_used": 34,
  "purity": 0.9533333333333334,
  "max_diff": 2.7755575615628914e-17
}
```

_Turn 15: 438 tokens, 5.94 s, context 19364_

## run 

command:
````
cd run2 && wc -l weights.csv nodes.csv && python3 -c "
import csv
r=list(csv.DictReader(open('weights.csv'))); print(len(r), r[39])
n=list(csv.DictReader(open('nodes.csv'))); print(len(n), n[149])"
````

```
exit code: 0   time: 0.02 s
--- stdout ---
  41 weights.csv
 151 nodes.csv
 192 total
40 {'node': '39', 'row': '7', 'col': '4', 'w1': '0.697616921109334', 'w2': '-0.824519455470688', 'w3': '0.969418980445616', 'w4': '1.02787503077762'}
150 {'flower': '149', 'node': '20'}

```

## view_image run2/map.png

```
You see it in the next message.
```

_Turn 16: 1413 tokens, 17.84 s, context 21528_

I verified everything independently and only had to make one small change.

**Checks performed**

- Wrote my own pure-Python implementation straight from the task text (z-score /n, 8×5 map, node k → row k//5, col k%5, init from `start[k]`, 10000 steps with `alpha = 0.5*(0.01/0.5)^(t/9999)`, `sigma = 3*(0.5/3)^(t/9999)`, `d2` = grid squared distance, tie → lower index) and compared: `max |his weights − mine| = 6.0e-15`, `qe = 0.376585634435244`, `te = 0.0`, `nodes_used = 34`, `purity = 0.953333…` — identical to his `results.json`. Nodes in `nodes.csv` match my best-node list exactly.
- `weights.csv`: 40 rows, header `node,row,col,w1..w4`, row/col correct, 15 significant digits (≥12 required). `nodes.csv`: 150 rows. `results.json` has exactly the five required keys, `max_diff = 2.8e-17` between the plain-loop and vectorised trainings.
- `map.png`: 1100×500 px (within 800–1200 wide), three panels with identical orientation (row 0 on top) and identical row/column ticks; U-matrix = mean distance to up/down/left/right neighbours (my recomputation matches the image: max 1.15 at node 10, min 0.40 at node 33); component plane is w3 = Petal.Length (z-scored, range −1.36…1.44, matching the image); 150 flowers spread inside their cells with distinct colour **and** marker per species and the legend outside the data (max 9 flowers per node, so the 3×3 offsets never overlap).

**Mistake found and fixed**

- `plot.py` had `from llm_tools import check_figure` and `check_figure(fig)`. The task allows only NumPy plus matplotlib ("no … other packages"), and `llm_tools` is a benchmark helper that would not be present in the test's empty folder — an ImportError would kill `plot.py` and produce no `map.png`. I deleted the import and the call; the figure is byte-for-byte the same layout and all outputs are unchanged (re-ran `python3 som.py` and `python3 plot.py` in a clean folder: same numbers, same 1100×500 image).

## finish wrong

mistakes:
````
Only one deviation, in plot.py: it imported and called `llm_tools.check_figure`. The task allows NumPy only ("no numba, SciPy or other packages"), and llm_tools is a benchmark helper that need not exist in the test's empty folder — the import would raise ImportError and no map.png would be written. I removed the `from llm_tools import check_figure` line and the `check_figure(fig)` call; nothing else changed and no result changed.

Everything else checked out against an independent implementation I wrote from the task text: z-score divided by n=150; 8x5 map with node k at row k//5, col k%5 initialised from start[k]; 10000 steps with alpha=0.5*(0.01/0.5)^(t/9999), sigma=3*(0.5/3)^(t/9999), d2 = squared grid distance, BMU tie broken to the lower index; both plain-loop and vectorised trainings run and compared (max_diff = 2.8e-17). Metrics match mine exactly: qe=0.3765856344352438, te=0.0, nodes_used=34, purity=0.9533333333333334. weights.csv (40 rows, 15 sig digits, correct row/col), nodes.csv (150 rows) and results.json (five keys) are correct. map.png is 1100x500 with three consistently oriented panels, U-matrix means over existing 4-neighbours matching my recomputation, the petal-length (w3) component plane, distinct colour+marker per species with the legend outside the data, and no overlapping points (max 9 flowers per node fits the 3x3 jitter).
````

```
Done.
```

