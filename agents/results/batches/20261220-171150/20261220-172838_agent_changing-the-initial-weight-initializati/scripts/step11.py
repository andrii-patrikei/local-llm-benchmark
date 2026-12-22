import numpy as np, som_lab
from som_lab import load_iris, train_som, evaluate
X, Xz, y = load_iris()
rows, cols = 8, 5

def perm(idx):  # index permutation for grid symmetry
    r, c = np.divmod(idx, cols)
    return {
        "id": idx,
        "fliprows": (7 - r) * cols + c,
        "flipcols": r * cols + (4 - c),
        "rot180": (7 - r) * cols + (4 - c),
    }

Wd, _ = train_som(Xz, seed=0, init="data")
Wn, _ = train_som(Xz, seed=0, init="normal")
idx = np.arange(40)
for name, p in perm(idx).items():
    d = np.abs(Wn - Wd[p]).max()
    print(f"seed0 Wn vs Wd[{name}]: max diff {d:.6f}")

# uniform init across seeds 0-9 as a sensitivity check
def mean_metrics(init, seeds):
    tes, qes = [], []
    for s in seeds:
        W, _ = train_som(Xz, seed=s, init=init)
        r = evaluate(Xz, W, y, rows=rows, cols=cols)
        tes.append(r["te"]); qes.append(r["qe"])
    return np.array(tes), np.array(qes)

tu, qu = mean_metrics("uniform", range(10))
print("uniform TE per seed:", [round(t,4) for t in tu], "mean %.4f sd %.4f" % (tu.mean(), tu.std(ddof=1)))

# more seeds: normal vs data, seeds 10-19
tn, _ = mean_metrics("normal", range(10, 20))
td2, _ = mean_metrics("data", range(10, 20))
print("seeds10-19 data  TE mean %.4f sd %.4f" % (td2.mean(), td2.std(ddof=1)))
print("seeds10-19 normal TE mean %.4f sd %.4f" % (tn.mean(), tn.std(ddof=1)))
print("paired equal on seeds10-19:", np.array_equal(tn, td2))