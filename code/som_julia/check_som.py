# check_som.py -- independent verification of the Julia SOM results.
# Recomputes z-scoring, BMU assignments and all metrics from iris.csv with
# numpy only, and compares against node_assignments.csv / som_weights.csv
# and the numbers printed by julia_run.log.
import csv
import numpy as np

NX, NY = 8, 5

# ---- Julia's printed results (from julia_run.log) ----
JL = {"qe_mean": 0.3664, "qe_max": 1.2174, "te": 0.0200, "te_count": 3,
      "nodes_used": 35, "purity": 0.9600, "pure_used": 30,
      "um_sum": 30.981727, "um_min": 0.5342, "um_max": 1.2544}

# ---- 1. reload iris.csv and z-score (sample std, ddof=1, like Julia) ----
with open("iris.csv") as f:
    rows = list(csv.reader(f))[1:]
X = np.array([[float(v) for v in r[:4]] for r in rows])
species = [r[4] for r in rows]
assert X.shape == (150, 4)
Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
print("z-score check: col means ~0 ->", np.allclose(Z.mean(axis=0), 0, atol=1e-12),
      "| col stds ~1 ->", np.allclose(Z.std(axis=0, ddof=1), 1, atol=1e-12))

# ---- 2. load Julia's outputs ----
with open("som_weights.csv") as f:
    wrows = list(csv.reader(f))[1:]
W = np.array([[float(v) for v in r[3:7]] for r in wrows])          # 40 x 4
wcol = np.array([int(r[1]) for r in wrows])
wrow = np.array([int(r[2]) for r in wrows])
wn = np.array([int(r[7]) for r in wrows])

with open("node_assignments.csv") as f:
    arows = list(csv.reader(f))[1:]
a_species = [r[1] for r in arows]
a_bmu = np.array([int(r[2]) for r in arows])
a_col = np.array([int(r[3]) for r in arows])
a_row = np.array([int(r[4]) for r in arows])
a_dist = np.array([float(r[5]) for r in arows])
assert a_species == species, "species order mismatch"
# node <-> (col,row) consistency between the two files
assert np.array_equal(wcol[a_bmu - 1], a_col) and np.array_equal(wrow[a_bmu - 1], a_row)
print("node/col/row consistency between the two CSVs: OK")

# ---- 3. recompute BMUs independently (first minimum on ties, like argmin) ----
d2 = ((Z[:, None, :] - W[None, :, :]) ** 2).sum(axis=2)             # 150 x 40
bmu_py = d2.argmin(axis=1) + 1                                      # 1-based
mismatch = int((bmu_py != a_bmu).sum())
print("BMU mismatches (numpy vs Julia):", mismatch, "/ 150")
assert mismatch == 0

# ---- 4. recompute metrics ----
qe_mean = float(np.sqrt(d2.min(axis=1)).mean())
qe_max = float(np.sqrt(d2.min(axis=1)).max())

# topographic error: best and 2nd-best BMU not 8-adjacent
def adjacent(a, b):  # a, b are 1-based node ids
    ca, ra = (a - 1) % NX + 1, (a - 1) // NX + 1
    cb, rb = (b - 1) % NX + 1, (b - 1) // NX + 1
    return a != b and abs(ca - cb) <= 1 and abs(ra - rb) <= 1

order = np.argsort(d2, axis=1, kind="stable")
b1, b2 = order[:, 0], order[:, 1]
te_count = int(sum(not adjacent(int(x) + 1, int(y) + 1) for x, y in zip(b1, b2)))
te = te_count / 150.0

counts = np.bincount(bmu_py - 1, minlength=40)   # bmu_py is 1-based
nodes_used = int((counts > 0).sum())

correct = 0
pure_used = 0
for k in np.nonzero(counts > 0)[0]:          # k is 0-based node index
    sp = [species[i] for i in range(150) if bmu_py[i] == k + 1]
    vals = [sp.count(s) for s in ("setosa", "versicolor", "virginica")]
    correct += max(vals)
    pure_used += int(max(vals) == len(sp))
purity = correct / 150.0

# U-matrix: mean 4-D Euclidean distance to 8-neighbours
pos = {(int(c), int(r)): i for i, (c, r) in enumerate(zip(wcol, wrow))}
U = np.zeros(40)
for i, (c, r) in enumerate(zip(wcol, wrow)):
    ds = []
    for dc in (-1, 0, 1):
        for dr in (-1, 0, 1):
            if dc == 0 and dr == 0:
                continue
            cc, rr = int(c) + dc, int(r) + dr
            if 1 <= cc <= NX and 1 <= rr <= NY:
                ds.append(np.linalg.norm(W[i] - W[pos[(cc, rr)]]))
    U[i] = np.mean(ds)

print()
print(f"{'metric':<22}{'Julia':>12}{'numpy':>12}  match")
checks = [
    ("QE mean", JL["qe_mean"], qe_mean, 1e-4),
    ("QE max", JL["qe_max"], qe_max, 1e-4),
    ("topographic error", JL["te"], te, 0),
    ("TE count", JL["te_count"], te_count, 0),
    ("nodes used", JL["nodes_used"], nodes_used, 0),
    ("purity", JL["purity"], purity, 0),
    ("pure used nodes", JL["pure_used"], pure_used, 0),
    ("U-matrix sum", JL["um_sum"], U.sum(), 1e-4),
    ("U-matrix min", JL["um_min"], U.min(), 1e-4),
    ("U-matrix max", JL["um_max"], U.max(), 1e-4),
]
ok = True
for name, jv, pv, tol in checks:
    match = abs(jv - pv) <= tol
    ok &= match
    print(f"{name:<22}{jv:>12.4f}{pv:>12.4f}  {'OK' if match else 'FAIL'}")
print()
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
assert ok

# also verify the n_samples column of som_weights.csv
assert np.array_equal(wn, counts), "n_samples column mismatch"
print("som_weights.csv n_samples column matches recomputed counts: OK")
