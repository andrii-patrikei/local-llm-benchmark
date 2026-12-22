import numpy as np, som_lab
from som_lab import load_iris, train_som
X, Xz, y = load_iris()
for seed in (42, 0):
    Wd, id_ = train_som(Xz, seed=42 if seed==42 else seed, init="data")
    Wn, in_ = train_som(Xz, seed=seed, init="normal")
    print(f"seed {seed}: info init {id_['init']!r} vs {in_['init']!r}")
    print("  W0[0] data  :", np.round(id_['W0'][0], 3))
    print("  W0[0] normal:", np.round(in_['W0'][0], 3))
    print("  W[0] data  :", np.round(Wd[0], 10))
    print("  W[0] normal:", np.round(Wn[0], 10))
    print("  exact equal:", np.array_equal(Wd, Wn), "max diff", np.abs(Wd-Wn).max())
    # trace final alpha
    a, s = som_lab.schedule(9999, 10000)
    print("  final alpha, sigma:", round(a,4), round(s,4))