import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
ROWS, COLS, N = 8, 5, 40

def comps(mask, cols=COLS):
    """# of 4-neighbour connected components among True entries of an 8x5 bool mask"""
    idx = [int(k) for k in np.flatnonzero(mask)]
    if not idx: return 0
    cells = {k: (k // cols, k % cols) for k in idx}
    cellset = set(cells.values())
    seen, ncomp = set(), 0
    for k in idx:
        if k in seen: continue
        ncomp += 1; stack = [k]; seen.add(k)
        while stack:
            r, c = cells[stack.pop()]
            for v in ((r+1,c),(r-1,c),(r,c+1),(r,c-1)):
                w = v[0]*cols + v[1]
                if v in cellset and w not in seen:
                    seen.add(w); stack.append(w)
    return ncomp

# hand checks on 2x3 grid (cols=3): expect 1 for {0,1,2}, 3 for {0,2,4}, 2 for {0,4}, 2 for {0,1,4}
for nodes, exp in [([0,1,2],1), ([0,2,4],3), ([0,4],2), ([0,1,4],2), ([],0)]:
    m = np.zeros(6, bool); m[nodes] = True
    got = comps(m, 3)
    print("hand check", nodes, "->", got, "expected", exp, "OK" if got == exp else "BAD")
# and on the real 8x5: nodes 0,1,5,6 (a 2x2 block) -> 1; 0,1,7 -> 2 ; 0,1,2,8,9 -> 2
for nodes, exp in [([0,1,5,6],1), ([0,1,7],2), ([0,1,2,8,9],2), ([0,7,32],3)]:
    m = np.zeros(N, bool); m[nodes] = True
    print("grid check", nodes, "->", comps(m), "expected", exp)

rows = []
for seed in range(20):
    W, info = som_lab.train_som(Xz, seed=seed)
    ev = som_lab.evaluate(Xz, W, y, ROWS, COLS)
    used = np.unique(som_lab.node_species(Xz, W, y))
    mask = np.ones(N, bool); mask[used] = False      # unused nodes
    unused = np.flatnonzero(mask)
    rows.append((seed, int(ev["nodes_used"]), len(unused), comps(mask), unused.tolist()))
    print("seed %2d used %2d unused %d comps %d nodes %s" % rows[-1])

n_le2 = sum(1 for r in rows if r[3] <= 2); n_ge3 = sum(1 for r in rows if r[3] >= 3)
print("<=2 comps: %d/20 ; >=3 comps: %d/20" % (n_le2, n_ge3))
print("unused counts:", [r[2] for r in rows])

# random baseline conditioned on each observed k (Monte Carlo)
rng = np.random.default_rng(20240)
for k in sorted(set(r[2] for r in rows)):
    draws = rng.integers(0, N, size=(300000, k))
    cs = np.array([comps(np.isin(np.arange(N), draws[i])) for i in range(len(draws))])
    print("k=%d random: P(<=2 comps)=%.4f P(>=3)=%.4f mean=%.2f  P(exactly k comps)=%.4f" %
          (k, (cs<=2).mean(), (cs>=3).mean(), cs.mean(), (cs==k).mean()))
# exact for k=5 (C(40,5)=658008) via the same component code
from itertools import combinations
cs5 = np.array([comps(np.isin(np.arange(N), c)) for c in combinations(range(N), 5)])
print("exact k=5: P(<=2)=%.4f P(>=3)=%.4f mean=%.3f" % ((cs5<=2).mean(), (cs5>=3).mean(), cs5.mean()))
