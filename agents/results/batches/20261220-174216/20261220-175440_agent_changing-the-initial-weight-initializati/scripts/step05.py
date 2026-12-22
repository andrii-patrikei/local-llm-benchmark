import numpy as np
from som_lab import load_iris, train_som, evaluate, distances

X, Xz, y = load_iris()
rows, cols = 8, 5

# symmetry check on seed 0 distance matrices
Wd, _ = train_som(Xz, seed=0, init="data")
Wn, _ = train_som(Xz, seed=0, init="normal", init_scale=0.05)
d2d = distances(Xz, Wd)
d2n = distances(Xz, Wn)
perms = {
    "identity": np.arange(rows*cols),
    "flip_cols": np.array([(k//cols)*cols + (cols-1-k%cols) for k in range(rows*cols)]),
    "flip_rows": np.array([(rows-1-k//cols)*cols + k%cols for k in range(rows*cols)]),
    "rot180":    np.array([(rows-1-k//cols)*cols + (cols-1-k%cols) for k in range(rows*cols)]),
}
for name, p in perms.items():
    print(f"seed0 d2_normal == d2_data[{name}]:", np.allclose(d2n, d2d[:, p]))

# 30 seeds: TE per init
te_d, te_n = [], []
n_diff = 0
for seed in range(30):
    Wd, _ = train_som(Xz, seed=seed, init="data")
    Wn, _ = train_som(Xz, seed=seed, init="normal", init_scale=0.05)
    a = evaluate(Xz, Wd, y, rows, cols)["te"]
    b = evaluate(Xz, Wn, y, rows, cols)["te"]
    te_d.append(a); te_n.append(b)
    if a != b: n_diff += 1
te_d = np.array(te_d); te_n = np.array(te_n)
print("seeds 0-29: TE differs on", n_diff, "of 30 seeds")
print("TE data  mean %.4f std %.4f min %.4f max %.4f" % (te_d.mean(), te_d.std(), te_d.min(), te_d.max()))
print("TE normal mean %.4f std %.4f min %.4f max %.4f" % (te_n.mean(), te_n.std(), te_n.min(), te_n.max()))
print("mean diff (normal - data) over 30 seeds: %.6f" % (te_n.mean()-te_d.mean()))