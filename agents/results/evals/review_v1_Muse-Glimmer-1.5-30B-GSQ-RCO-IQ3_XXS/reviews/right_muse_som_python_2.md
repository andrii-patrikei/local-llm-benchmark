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

_Turn 1: 125 tokens, 4.02 s, context 5695_

Checking your SOM against the spec — verifying the training, metrics and plot from scratch.

## run 

command:
````
ls -l; head iris.csv; head start.csv; head order.csv; wc -l iris.csv start.csv order.csv; python3 -c "import matplotlib; print(matplotlib.__version__)" ; ls -la *.py 2>&1
````

```
exit code: 0   time: 0.12 s   largest memory: 36 MB
--- stdout ---
total 56
-rw-rw-r-- 1 amtii amtii  4026 Dec 24 11:55 iris.csv
-rw-rw-r-- 1 amtii amtii 32702 Dec 24 11:55 order.csv
-rw-rw-r-- 1 amtii amtii  4466 Dec 24 11:55 plot.py
-rw-rw-r-- 1 amtii amtii  5562 Dec 24 11:55 som.py
-rw-rw-r-- 1 amtii amtii   133 Dec 24 11:55 start.csv
"Sepal.Length","Sepal.Width","Petal.Length","Petal.Width","Species"
5.1,3.5,1.4,0.2,"setosa"
4.9,3,1.4,0.2,"setosa"
4.7,3.2,1.3,0.2,"setosa"
4.6,3.1,1.5,0.2,"setosa"
5,3.6,1.4,0.2,"setosa"
5.4,3.9,1.7,0.4,"setosa"
4.6,3.4,1.4,0.3,"setosa"
5,3.4,1.5,0.2,"setosa"
4.4,2.9,1.4,0.2,"setosa"
flower
8
34
89
87
77
100
42
59
84
flower
90
127
27
83
1
21
63
61
98
  151 iris.csv
   41 start.csv
10001 order.csv
10193 total
3.11.2
-rw-rw-r-- 1 amtii amtii 4466 Dec 24 11:55 plot.py
-rw-rw-r-- 1 amtii amtii 5562 Dec 24 11:55 som.py

```

_Turn 2: 148 tokens, 2.02 s, context 6304_

## run 

command:
````
python3 -c "import llm_tools; print(llm_tools)" 2>&1; find / -name "*llm_tools*" 2>/dev/null | head; timeout 120 python3 som.py; echo exit:$?; cat results.json; head weights.csv; head nodes.csv
````

```
exit code: 0   time: 1.51 s   largest memory: 46 MB
--- stdout ---
<module 'llm_tools' from '~/LLMs/local-llm-benchmark/tools/llm_tools/__init__.py'>
~/LLMs/local-llm-benchmark/tools/tests/test_llm_tools.py
~/LLMs/local-llm-benchmark/tools/llm_tools
~/LLMs/local-llm-benchmark/tools/llm_tools.egg-info
~/.venvs/agents/lib/python3.14/site-packages/__editable__.llm_tools-0.2.0.pth
~/.venvs/agents/lib/python3.14/site-packages/__editable___llm_tools_0_2_0_finder.py
~/.venvs/agents/lib/python3.14/site-packages/__pycache__/__editable___llm_tools_0_2_0_finder.cpython-314.pyc
~/.venvs/agents/lib/python3.14/site-packages/llm_tools-0.2.0.dist-info
qe=0.3765856344352438 te=0.0 nodes_used=34 purity=0.9533333333333334 max_diff=2.7755575615628914e-17
exit:0
{
  "qe": 0.3765856344352438,
  "te": 0.0,
  "nodes_used": 34,
  "purity": 0.9533333333333334,
  "max_diff": 2.7755575615628914e-17
}node,row,col,w1,w2,w3,w4
0,0,0,-0.536106561839028,2.07660895144249,-1.30477013598637,-1.21815222185283
1,0,1,-0.884163981006281,1.3774721941824,-1.30741487707631,-1.26091537516612
2,0,2,-1.18571371720632,0.827239057127371,-1.30001399890487,-1.26451642440214
3,0,3,-1.38230322655713,0.319181710814797,-1.33493191216152,-1.30604403101913
4,0,4,-1.52875698508794,-0.0926246522031781,-1.35694060782981,-1.32597339040366
5,1,0,-0.65237662296549,1.68478374540458,-1.23203499275422,-1.20064158733539
6,1,1,-0.804031051136828,1.14561827459578,-1.27597818917621,-1.19681788629171
7,1,2,-0.931451656196076,0.724696934497015,-1.27161752489869,-1.21744516541413
8,1,3,-1.14686757390162,0.171823284184064,-1.25506490714622,-1.25001378162007
flower,node
0,6
1,8
2,3
3,4
4,1
5,0
6,2
7,7
8,4

```

_Turn 3: 200 tokens, 7.88 s, context 7275_

## run 

command:
````
grep -rn "check_figure" ~/LLMs/local-llm-benchmark/tools/llm_tools/ | head -20; sed -n '1,120p' ~/LLMs/local-llm-benchmark/tools/llm_tools/__init__.py
````

```
exit code: 0   time: 0.01 s
--- stdout ---
~/LLMs/local-llm-benchmark/tools/llm_tools/__init__.py:3:    from llm_tools import check_figure, check_plotly, jitter_in_cells, grid_imshow
~/LLMs/local-llm-benchmark/tools/llm_tools/__init__.py:5:from .plotcheck import check_figure, grid_imshow
~/LLMs/local-llm-benchmark/tools/llm_tools/__init__.py:9:__all__ = ["check_figure", "grid_imshow", "check_plotly", "jitter_in_cells"]
~/LLMs/local-llm-benchmark/tools/llm_tools/plotcheck.py:3:check_figure(fig) returns a list of problem strings (empty list = OK) and prints them.
~/LLMs/local-llm-benchmark/tools/llm_tools/plotcheck.py:121:def check_figure(fig, min_point_gap=0.5, verbose=True):
~/LLMs/local-llm-benchmark/tools/llm_tools/plotcheck.py:191:        print("check_figure:", "OK" if not problems else f"{len(problems)} problem(s)")
"""Helpers for a local coding model: check plots before saving them.

    from llm_tools import check_figure, check_plotly, jitter_in_cells, grid_imshow
"""
from .plotcheck import check_figure, grid_imshow
from .plotly_check import check_plotly
from .jitter import jitter_in_cells

__all__ = ["check_figure", "grid_imshow", "check_plotly", "jitter_in_cells"]

--- stderr ---
grep: ~/LLMs/local-llm-benchmark/tools/llm_tools/__pycache__/__init__.cpython-314.pyc: binary file matches
grep: ~/LLMs/local-llm-benchmark/tools/llm_tools/__pycache__/plotcheck.cpython-314.pyc: binary file matches

```

_Turn 4: 253 tokens, 4.82 s, context 8006_

## run 

command:
````
python3 plot.py; echo exit:$?; ls -l map.png; python3 -c "
import csv,collections
print(collections.Counter([r['node'] for r in csv.DictReader(open('nodes.csv'))]).most_common(10))
import subprocess; print(subprocess.run(['identify','map.png'],capture_output=True,text=True).stdout if False else '')
from PIL import Image; print(Image.open('map.png').size)
"
````

```
exit code: 0   time: 0.51 s   largest memory: 60 MB
--- stdout ---
check_figure: OK
exit:0
-rw-rw-r-- 1 amtii amtii 53469 Dec 24 11:55 map.png
[('30', 9), ('7', 8), ('19', 7), ('18', 7), ('6', 6), ('8', 6), ('4', 6), ('0', 6), ('5', 6), ('20', 6)]

(1100, 500)

```

_Turn 5: 842 tokens, 8.8 s, context 8991_

The main program runs, but the plot imports an extra package not allowed by the task. I'll verify the numbers independently before fixing that.

## write_file verify.py

text:
````
import csv, json, math
rows=[]; species=[]
for r in csv.DictReader(open('iris.csv')):
    rows.append([float(r['Sepal.Length']),float(r['Sepal.Width']),float(r['Petal.Length']),float(r['Petal.Width'])])
    species.append(r['Species'])
def load(p):
    return [int(next(iter(r.values()))) for r in csv.DictReader(open(p))]
start=load('start.csv'); order=load('order.csv')
n=150
mean=[sum(r[j] for r in rows)/n for j in range(4)]
std=[math.sqrt(sum((r[j]-mean[j])**2 for r in rows)/n) for j in range(4)]
X=[[ (r[j]-mean[j])/std[j] for j in range(4)] for r in rows]
w=[X[start[k]][:] for k in range(40)]
for t in range(10000):
    x=X[order[t]]
    best=None; bd=None
    for k in range(40):
        d=sum((x[j]-w[k][j])**2 for j in range(4))
        if bd is None or d<bd: bd=d; best=k
    alpha=0.5*(0.01/0.5)**(t/9999); sigma=3*(0.5/3)**(t/9999)
    for k in range(40):
        d2=(k//5-best//5)**2+(k%5-best%5)**2
        f=alpha*math.exp(-d2/(2*sigma*sigma))
        for j in range(4): w[k][j]+=f*(x[j]-w[k][j])
# metrics
qe_sum=0; bmu=[]; te=0; used=set()
for i in range(150):
    dists=sorted([(sum((X[i][j]-w[k][j])**2 for j in range(4)),k) for k in range(40)])
    bmu.append(dists[0][1]); used.add(dists[0][1]); qe_sum+=math.sqrt(dists[0][0])
    if not (abs(dists[0][1]//5-dists[1][1]//5)<=1 and abs(dists[0][1]%5-dists[1][1]%5)<=1): te+=1
pur=0
for k in range(40):
    c={}
    for i in range(150):
        if bmu[i]==k: c[species[i]]=c.get(species[i],0)+1
    if c: pur+=max(c.values())
print("qe",qe_sum/150,"te",te/150,"used",len(used),"purity",pur/150)
# compare weights.csv
wv=[[float(r[f'w{j}']) for j in range(1,5)] for r in csv.DictReader(open('weights.csv'))]
print("max weight diff vs indep", max(abs(wv[k][j]-w[k][j]) for k in range(40) for j in range(4)))
print("nodes match", all(int(r['node'])==bmu[int(r['flower'])] for r in csv.DictReader(open('nodes.csv'))))
print("results", json.load(open('results.json')))

````

```
verify.py: 42 lines written.
```

_Turn 6: 48 tokens, 0.37 s, context 9067_

## run timeout 120 python3 verify.py

```
exit code: 0   time: 0.41 s   largest memory: 10 MB
--- stdout ---
qe 0.37658563443524357 te 0.0 used 34 purity 0.9533333333333334
max weight diff vs indep 5.995204332975845e-15
nodes match True
results {'qe': 0.3765856344352438, 'te': 0.0, 'nodes_used': 34, 'purity': 0.9533333333333334, 'max_diff': 2.7755575615628914e-17}

```

_Turn 7: 56 tokens, 0.71 s, context 9276_

## view_image map.png

```
You see it in the next message.
```

_Turn 8: 188 tokens, 10.42 s, context 10221_

## run sed -n '121,200p' ~/LLMs/local-llm-benchmark/tools/llm_tools/plotcheck.py

```
exit code: 0   time: 0.0 s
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


def grid_imshow(ax, values, origin="lower", **kw):
    """Draw a (rows, cols) grid so cell (r, c) is centred at x=c, y=r.

    Scatter points placed at (col, row) then line up with the cells, whatever

```

_Turn 9: 292 tokens, 10.62 s, context 11453_

The SOM results match an independent implementation. The only flaw is the forbidden `llm_tools` import in plot.py — removing it.

## edit_file plot.py import matplotlib.pyplot as plt

old:
````
import matplotlib.pyplot as plt
from llm_tools import check_figure
````

```
plot.py: changed.
```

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

_Turn 10: 204 tokens, 6.74 s, context 11705_

## run 

command:
````
mkdir -p /tmp/test_empty && cp som.py plot.py iris.csv start.csv order.csv /tmp/test_empty/ && cd /tmp/test_empty && timeout 120 python3 som.py && timeout 60 python3 plot.py && ls -l && python3 -c "from PIL import Image; print(Image.open('map.png').size)" && cat results.json; rm -f /tmp/test_empty/verify.py; grep -n llm_tools plot.py som.py || echo "no llm_tools"
````

```
exit code: 0   time: 0.73 s   largest memory: 64 MB
--- stdout ---
qe=0.3765856344352438 te=0.0 nodes_used=34 purity=0.9533333333333334 max_diff=2.7755575615628914e-17
total 124
-rw-rw-r-- 1 amtii amtii  4026 Dec 24 11:56 iris.csv
-rw-rw-r-- 1 amtii amtii 53469 Dec 24 11:56 map.png
-rw-rw-r-- 1 amtii amtii  1053 Dec 24 11:56 nodes.csv
-rw-rw-r-- 1 amtii amtii 32702 Dec 24 11:56 order.csv
-rw-rw-r-- 1 amtii amtii  4409 Dec 24 11:56 plot.py
-rw-rw-r-- 1 amtii amtii   133 Dec 24 11:56 results.json
-rw-rw-r-- 1 amtii amtii  5562 Dec 24 11:56 som.py
-rw-rw-r-- 1 amtii amtii   133 Dec 24 11:56 start.csv
-rw-rw-r-- 1 amtii amtii  3223 Dec 24 11:56 weights.csv
(1100, 500)
{
  "qe": 0.3765856344352438,
  "te": 0.0,
  "nodes_used": 34,
  "purity": 0.9533333333333334,
  "max_diff": 2.7755575615628914e-17
}no llm_tools

```

_Turn 11: 87 tokens, 1.17 s, context 12172_

## run rm -f verify.py weights.csv nodes.csv results.json map.png; ls -l

```
exit code: 0   time: 0.01 s
--- stdout ---
total 60
-rw-rw-r-- 1 amtii amtii  4026 Dec 24 11:55 iris.csv
-rw-rw-r-- 1 amtii amtii 32702 Dec 24 11:55 order.csv
-rw-rw-r-- 1 amtii amtii  4409 Dec 24 11:56 plot.py
-rw-rw-r-- 1 amtii amtii  5562 Dec 24 11:55 som.py
-rw-rw-r-- 1 amtii amtii   133 Dec 24 11:55 start.csv
drwxrwxr-x 3 amtii amtii  4096 Dec 24 11:55 tmp

```

_Turn 12: 203 tokens, 5.92 s, context 12555_

## finish wrong

mistakes:
````
som.py was correct: independently reimplemented training/metrics and matched weights (max diff ~6e-15), qe/te/nodes_used/purity. plot.py was wrong: it imported `from llm_tools import check_figure` and called check_figure(fig), violating the task's restriction to NumPy/matplotlib only (no other packages) and would fail in an empty folder without llm_tools. Fixed by removing the import and the check_figure call; re-ran python3 som.py and python3 plot.py in a clean folder, producing correct results and a 1100x500 map.png.
````

```
Done.
```

