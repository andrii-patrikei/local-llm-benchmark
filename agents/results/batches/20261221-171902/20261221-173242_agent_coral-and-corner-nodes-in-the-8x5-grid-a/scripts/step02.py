import som_lab, numpy as np
from math import comb
from itertools import combinations

X, Xz, y = som_lab.load_iris()

def edge_mask(rows=8, cols=5):
    r = np.arange(rows)[:, None]; c = np.arange(cols)[None, :]
    return ((r == 0) | (r == rows-1) | (c == 0) | (c == cols-1)).ravel()

EM = edge_mask()
n_edge = int(EM.sum()); n_tot = EM.size
print("edge nodes:", n_edge, "/", n_tot, "=", n_edge/n_tot)

# adjacency counts in grid (4-neighbour and 8-neighbour)
def adj_pairs(rows=8, cols=5, diag=False):
    pairs = set()
    for i in range(rows*cols):
        r, c = divmod(i, cols)
        for dr in (-1,0,1):
            for dc in (-1,0,1):
                if dr==0 and dc==0: continue
                if not diag and abs(dr)+abs(dc)!=1: continue
                nr, nc = r+dr, c+dc
                if 0<=nr<rows and 0<=nc<cols:
                    pairs.add(tuple(sorted((i, nr*cols+nc))))
    return len(pairs)
A4 = adj_pairs(diag=False); A8 = adj_pairs(diag=True)
print("adjacent pairs: 4-neighbour", A4, " 8-neighbour", A8)

def run_seed(seed):
    W, info = som_lab.train_som(Xz, seed=seed)
    assign = som_lab.node_species(Xz, W, y)
    used = np.unique(assign)
    empty = np.setdiff1d(np.arange(40), used)
    return empty

def hyper_upper(k, n_edge, n_tot):
    # P(random k-subset has edge count >= observed) handled by caller; here just count
    return None

def perm_test(empty, n_pairs_total, diag):
    k = len(empty); obs = 0
    for a, b in combinations(sorted(empty), 2):
        ra, ca = divmod(a, 5); rb, cb = divmod(b, 5)
        if max(abs(ra-rb), abs(ca-cb)) == 1: obs += 1
    # enumerate random k-subsets (exact)
    cnt = 0; tot = 0
    for sub in combinations(range(40), k):
        tot += 1
        o = sum(1 for a, b in combinations(sub, 2)
                if max(abs(divmod(a,5)[0]-divmod(b,5)[0]), abs(divmod(a,5)[1]-divmod(b,5)[1])) == 1)
        if o >= obs: cnt += 1
    return obs, cnt/tot, tot

for label, seeds in [("seeds 0-19", range(20)), ("seeds 100-119", range(100,120))]:
    shares = []; kempty = []
    p_edge = []; p_clust8 = []
    for s in seeds:
        empty = run_seed(s)
        kempty.append(len(empty))
        sh = EM[empty].mean()
        shares.append(sh)
        # hypergeometric: P(edge count >= obs) and (<= obs)
        e = int(EM[empty].sum()); k = len(empty)
        hi = sum(comb(n_edge, i)*comb(40-n_edge, k-i) for i in range(e, k+1)) / comb(40, k)
        lo = sum(comb(n_edge, i)*comb(40-n_edge, k-i) for i in range(0, e+1)) / comb(40, k)
        p_edge.append((hi, lo))
        obs, p8, tot = perm_test(empty, A8, True)
        p_clust8.append(p8)
    shares = np.array(shares)
    print(f"\n{label}: k empty mean {np.mean(kempty):.2f} (range {min(kempty)}-{max(kempty)})")
    print(f"  edge share: mean {shares.mean():.3f}, per-seed {np.round(shares,2).tolist()}")
    print(f"  seeds with share >= 0.55: {(shares>=0.55).sum()}, > 0.55: {(shares>0.55).sum()}, >= 0.40: {(shares>=0.40).sum()}, > 0.35: {(shares>0.35).sum()}")
    hi = np.array([p[0] for p in p_edge]); lo = np.array([p[1] for p in p_edge])
    print(f"  hypergeom p(edge>=obs): median {np.median(hi):.3f}, p(edge<=obs): median {np.median(lo):.3f}")
    print(f"  clustering (8-adjacent pairs): mean p-value {np.mean(p_clust8):.3f}, seeds with p<0.05: {(np.array(p_clust8)<0.05).sum()}")