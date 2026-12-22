import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
for s in [1, 2, 3]:
    Wd, _ = som_lab.train_som(Xz, seed=s, init="data")
    Wn, _ = som_lab.train_som(Xz, seed=s, init="normal")
    bd = np.bincount(som_lab.node_species(Xz, Wd, y), minlength=40) > 0
    bn = np.bincount(som_lab.node_species(Xz, Wn, y), minlength=40) > 0
    # compare sorted positions of USED nodes
    pd = np.sort(Wd[bd].ravel()); pn = np.sort(Wn[bn].ravel())
    print("seed", s, "used nodes %d/%d, sorted weight values max diff %.2e" % (bd.sum(), bn.sum(), np.abs(pd-pd).max() if False else np.abs(pd-pn).max()))
    # also unused nodes difference
    print("   unused-node weight max diff %.3f" % np.abs(Wd[~bd]-Wn[~bn]).max() if (~bd).sum()==(~bn).sum() else "   unused counts differ")