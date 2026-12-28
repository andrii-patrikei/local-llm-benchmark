import movement_lab as ml, numpy as np
X,y,child=ml.load("spectr")
print("n", len(child))
def crawl_frac(seed):
    Z, W = ml.train_map(X, seed)
    Zte, Wte = ml.standardize(X, X)
    lab = ml.read_prototypes(Z, W)
    for c in child:
        tr = np.where(child==c)[0]
        te = np.where(child==c[1])[0]
        gtr, gte = lab[dist(Z, W).argmin(1)], lab[dist(Z, W).argmin(1)]
        print(c, "te", te, "hits", int(np.sum(gte==y[te])))
    return np.mean([int(np.sum(gte==y[te]))/len(te) for te in child])
for s in range(5):
    print("seed", s, "mean", crawl_frac(s), "frac", np.mean([crawl_frac(s) for s in range(5)]))
print("overall mean", np.mean([crawl_frac(s) for s in range(5)]), "count", int(np.sum([crawl_frac(s) for s in range(5)])))
