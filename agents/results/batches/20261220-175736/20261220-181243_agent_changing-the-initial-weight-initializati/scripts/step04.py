import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5
same_set = 0; same_d2 = 0
sym_hits = {"identity":0, "rowflip":0, "colflip":0, "rot180":0, "other_perm":0}
for s in range(30):
    Wd,_ = som_lab.train_som(Xz, seed=s, init="data")
    Wn,_ = som_lab.train_som(Xz, seed=s, init="normal", init_scale=0.05)
    # same weight multiset?
    if np.array_equal(np.sort(Wd,axis=0), np.sort(Wn,axis=0)):
        same_set += 1
    # find permutation: match each normal node to closest data node weight
    D = ((Wn[:,None,:]-Wd[None,:,:])**2).sum(-1)
    perm = D.argmin(1)
    if len(np.unique(perm)) == rows*cols:
        same_d2 += 1  # unique bijection exists
        # test named symmetries
        def check(name, f):
            p = np.array([f(k) for k in range(rows*cols)])
            return np.array_equal(perm, p)
        ident = check("identity", lambda k: k)
        rf = check("rowflip", lambda k: (rows-1-k//cols)*cols + k%cols)
        cf = check("colflip", lambda k: (k//cols)*cols + (cols-1-k%cols))
        r180 = check("rot180", lambda k: (rows-1-k//cols)*cols + (cols-1-k%cols))
        if ident: sym_hits["identity"] += 1
        elif rf: sym_hits["rowflip"] += 1
        elif cf: sym_hits["colflip"] += 1
        elif r180: sym_hits["rot180"] += 1
        else: sym_hits["other_perm"] += 1
print("seeds where weight multisets match: %d/30" % same_set)
print("seeds with unique node bijection: %d/30" % same_d2)
print("symmetry breakdown over the 30:", sym_hits)
