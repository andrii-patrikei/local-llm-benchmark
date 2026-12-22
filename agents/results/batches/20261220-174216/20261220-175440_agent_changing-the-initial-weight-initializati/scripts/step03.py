import numpy as np
from som_lab import load_iris, train_som, evaluate

X, Xz, y = load_iris()
maxdiff = 0.0
te_diffs = []
for seed in range(11):  # 0-9 plus 42
    Wd, _ = train_som(Xz, seed=seed, init="data")
    Wn, _ = train_som(Xz, seed=seed, init="normal", init_scale=0.05)
    md = evaluate(Xz, Wd, y, 8, 5)
    mn = evaluate(Xz, Wn, y, 8, 5)
    d = float(np.abs(Wd - Wn).max())
    te_diffs.append((seed, md["te"] - mn["te"]))
    if seed != 42:
        maxdiff = max(maxdiff, d)
    print(f"seed {seed}: max |W_data - W_normal| = {d:.2e}, TE diff = {md['te']-mn['te']:.6f}, W identical={np.array_equal(Wd,Wn)}")
print("max weight diff over seeds 0-9:", f"{maxdiff:.2e}")
print("per-seed TE differences (data - normal), seeds 0-9:", [t[1] for t in te_diffs[:10]])