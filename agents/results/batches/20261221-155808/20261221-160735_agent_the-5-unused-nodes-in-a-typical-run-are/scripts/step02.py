import som_lab, numpy as np
from itertools import combinations

X, Xz, y = som_lab.load_iris()
ROWS, COLS, N = 8, 5, 40

def comps(mask):
    """number of 4-neighbour connected components among True nodes in an 8x5 grid"""
    idx = np.flatnonzero(mask)
    if len(idx) == 0: return 0
    pos = {int(k): (k // COLS, k % COLS) for k in idx}
    seen = set(); ncomp = 0
    for k in pos:
        if k in seen: continue
        ncomp += 1; stack = [k]; seen.add(k)
        while stack:
            u = stack.pop()
            r, c = pos[u]
            for v in ((r+1,c),(r-1,c),(r,c+1),(r,c-1)):
                w = v[0]*COLS + v[1]
                if v in pos and w not in seen:
                    seen.add(w); stack.append(w)
    return ncomp

# sanity check on a tiny hand-made example: 2x3 grid, nodes {0,2,4} -> 3 comps; {0,1,2}->1; {0,4}->2
mask = np.zeros(6, bool); mask[[0,2,4]] = True; print("hand check [0,2,4] on 2x3:", comps(mask))
mask2 = np.zeros(6, bool); mask2[[0,1,2]] = True; print("hand check [0,1,2]:", comps(mask2))

# actual seeds
rows = []
for seed in range(20):
    W, info = som_lab.train_som(Xz, seed=seed)
    ev = som_lab.evaluate(Xz, W, y, ROWS, COLS)
    used = np.unique(som_lab.node_species(Xz, W, y))
    mask = np.zeros(N, bool); mask[used] = False
    unused = np.flatnonzero(mask)
    rows.append((seed, ev["nodes_used"], len(unused), comps(mask), tuple(unused.tolist()), ev["qe"], ev["te"]))

for r in rows:
    print("seed %2d used %2d unused %d comps %d nodes %s qe %.4f te %.4f" % r[:5] + ("",) if False else
          "seed %2d used %2d unused %d comps %d qe %.4f te %.4f nodes %s" % (r[0],r[1],r[2],r[3],r[5],r[6],list(r[4])))

n_le2 = sum(1 for r in rows if r[3] <= 2)
n_ge3 = sum(1 for r in rows if r[3] >= 3)
print("seeds with <=2 components: %d/20 ; with >=3: %d/20" % (n_le2, n_ge3))
print("unused counts:", [r[2] for r in rows], "component counts:", [r[3] for r in rows])

# random-placement baseline, conditioned on the same k
rng = np.random.default_rng(12345)
for k in sorted(set(r[2] for r in rows)):
    draws = rng.integers(0, N, size=(200000, k))
    cs = np.empty(200000, int)
    for i in range(200000):
        cs[i] = comps(np.isin(np.arange(N), draws[i]))
    print("k=%d  P(<=2 comps) = %.4f  P(>=3) = %.4f  mean comps %.2f" % (k, (cs<=2).mean(), (cs>=3).mean(), cs.mean()))
