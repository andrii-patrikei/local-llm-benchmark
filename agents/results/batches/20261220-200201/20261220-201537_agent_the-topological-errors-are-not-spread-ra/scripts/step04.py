import som_lab, numpy as np, inspect

X, Xz, y = som_lab.load_iris()
cols = 5

# --- (2) adjacency rule: show library source line and verify reproduction on seeds incl. 42
src = inspect.getsource(som_lab.topographic_error)
print("library adjacency line:", [l.strip() for l in src.splitlines() if "adjacent =" in l])

def my_adj(b1, b2, cols):
    r1,c1 = np.divmod(b1,cols); r2,c2 = np.divmod(b2,cols)
    return (np.abs(r1-r2)<=1) & (np.abs(c1-c2)<=1)

mismatch = 0
for seed in [42, 0, 1, 2, 3, 7, 8, 19]:
    W, _ = som_lab.train_som(Xz, seed=seed)
    d2 = som_lab.distances(Xz, W)
    order = np.argsort(d2, axis=1); b1, b2 = order[:,0], order[:,1]
    my_te = float((~my_adj(b1,b2,cols)).mean())
    lib_te = som_lab.topographic_error(d2, cols)
    if my_te != lib_te: mismatch += 1
print("TE mismatch (mine vs library) on 8 seeds incl 42:", mismatch)

# --- (1) true overlap region: intersection of versicolor (3.00-5.10) and virginica (4.50-6.90) petal length
pl = X[:,2]
in_overlap = (pl >= 4.5) & (pl <= 5.1)
is_set = y=="setosa"; is_vv = ~is_set
print("vv samples in true overlap band [4.5,5.1]: %d of 100 (%.2f)" % (in_overlap[is_vv].sum(), in_overlap[is_vv].mean()))

err_in_ov, err_tot, nonerr_in_ov, nonerr_tot = 0, 0, 0, 0
per_seed_err_in = []
for seed in range(20):
    W, _ = som_lab.train_som(Xz, seed=seed)
    d2 = som_lab.distances(Xz, W)
    order = np.argsort(d2, axis=1); b1, b2 = order[:,0], order[:,1]
    err = ~my_adj(b1,b2,cols)
    ev = np.where(err & is_vv)[0]
    err_in_ov += int(in_overlap[ev].sum()); err_tot += len(ev)
    nev = np.where(~err & is_vv)[0]
    nonerr_in_ov += int(in_overlap[nev].sum()); nonerr_tot += len(nev)
    if len(ev): per_seed_err_in.append((seed, int(in_overlap[ev].sum()), len(ev)))
print("vv TE errors in overlap band: %d of %d (%.3f)" % (err_in_ov, err_tot, err_in_ov/err_tot))
print("vv non-error samples in overlap band: %d of %d (%.3f)" % (nonerr_in_ov, nonerr_tot, nonerr_in_ov/nonerr_tot))
print("per-seed (seed, errors_in_overlap, errors):", per_seed_err_in)