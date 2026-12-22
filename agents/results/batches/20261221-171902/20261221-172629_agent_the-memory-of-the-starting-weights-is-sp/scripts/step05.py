import numpy as np, som_lab

X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5

def masks(used):
    """Return three per/interior masks for used nodes."""
    edgeA = np.zeros(rows*cols, bool)   # used node with >=1 unused 4-neighbour (grid border ignored)
    edgeB = np.zeros(rows*cols, bool)   # used node with >=1 neighbour unused OR off-grid
    interior = np.zeros(rows*cols, bool)  # used node with all 4-neighbours used (literal parenthetical)
    for k in range(rows*cols):
        if not used[k]: continue
        r, c = divmod(k, cols)
        nb = []
        if r > 0: nb.append(k-cols)
        if r < rows-1: nb.append(k+cols)
        if c > 0: nb.append(k-1)
        if c < cols-1: nb.append(k+1)
        has_unused = any(not used[n] for n in nb)
        on_border = (r==0 or r==rows-1 or c==0 or c==cols-1)
        edgeA[k] = has_unused
        edgeB[k] = has_unused or on_border
        interior[k] = not has_unused
    return edgeA, edgeB, interior

# hand check on 3x2, used={0,1,3,5}: node0 nb={1,2}: 2 unused -> edgeA; on border -> edgeB.
# node1 nb={0,3} both used -> interior, not border -> not edge. node3 nb={1,5,2} -> edgeA; border? r=1,c=1 no -> edgeB yes.
# node5 nb={3,4} -> edgeA; border r=2 -> edgeB. expect edgeA=[T,T,F,T,F,T], edgeB same, interior=[F,F,F,T,F,F]
u = np.array([True,True,False,True,False,True])
a,b,i = masks(u)
print("hand check edgeA:", a, "edgeB:", b, "interior:", i)

res = {k: [] for k in ["baseA","baseB","baseI","topA","topB","topI","top_used","top_unused"]}
for seed in range(20):
    W, info = som_lab.train_som(Xz, rows=rows, cols=cols, steps=10000, seed=seed)
    d2 = som_lab.distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    used = np.zeros(rows*cols, bool); used[np.unique(assign)] = True
    eA, eB, iM = masks(used)
    disp = np.linalg.norm(W - info["W0"], axis=1)
    top10 = np.argsort(disp)[:10]
    nu = int(used.sum())
    res["baseA"].append(eA.sum()/nu); res["baseB"].append(eB.sum()/nu); res["baseI"].append(iM.sum()/nu)
    res["topA"].append(eA[top10].mean()); res["topB"].append(eB[top10].mean()); res["topI"].append(iM[top10].mean())
    res["top_used"].append(int(used[top10].sum()))

for name, v in res.items():
    arr = np.array(v, dtype=float)
    print(f"{name:10s} mean={arr.mean():.3f} min={arr.min():.2f} max={arr.max():.2f}")

# counts vs thresholds per reading
for name in ["topA","topB","topI"]:
    arr = np.array(res[name])
    print(name, "seeds >0.5:", int((arr>0.5).sum()), ">0.4:", int((arr>0.4).sum()), "<0.4:", int((arr<0.4).sum()))
print("top10_used per seed:", res["top_used"])
