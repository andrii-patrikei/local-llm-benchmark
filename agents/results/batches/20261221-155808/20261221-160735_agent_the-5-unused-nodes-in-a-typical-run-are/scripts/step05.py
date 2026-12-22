import som_lab, numpy as np, math
from itertools import combinations

X, Xz, y = som_lab.load_iris()
ROWS, COLS, N = 8, 5, 40

def comps(mask, conn4=True):
    idx = [int(k) for k in np.flatnonzero(mask)]
    if not idx: return 0
    cells = {k: (k//COLS, k%COLS) for k in idx}
    cs = set(cells.values()); seen=set(); nc=0
    nbrs = [(1,0),(-1,0),(0,1),(0,-1)] + ([(dr,dc) for dr in (-1,0,1) for dc in (-1,0,1)] if not conn4 else [])
    for k in idx:
        if k in seen: continue
        nc+=1; st=[k]; seen.add(k)
        while st:
            r,c = cells[st.pop()]
            for dr,dc in nbrs:
                w=(r+dr)*COLS+(c+dc)
                if (r+dr,c+dc) in cs and w not in seen:
                    seen.add(w); st.append(w)
    return nc

seeds = list(range(50))
rec = []
for s in seeds:
    W, info = som_lab.train_som(Xz, seed=s)
    ev = som_lab.evaluate(Xz, W, y, ROWS, COLS)
    used = np.unique(som_lab.node_species(Xz, W, y))
    m = np.ones(N, bool); m[used]=False
    rec.append((s, int(ev["nodes_used"]), int(m.sum()), comps(m), comps(m, conn4=False), ev["qe"], ev["te"]))
le2 = sum(1 for r in rec if r[3] <= 2); le2_8 = sum(1 for r in rec if r[4] <= 2)
print("50 seeds (0-49): <=2 comps (4-neighbour) %d/50 ; (8-neighbour) %d/50 ; >=3 (4n) %d/50" % (le2, le2_8, 50-le2))
print("unused count histogram:", np.bincount([r[2] for r in rec], minlength=7))
print("comps histogram (4n):", np.bincount([r[3] for r in rec], minlength=7))
print("QE mean %.4f  TE mean %.4f  range TE %.4f-%.4f" % (np.mean([r[5] for r in rec]), np.mean([r[6] for r in rec]), min(r[6] for r in rec), max(r[6] for r in rec)))

# random baselines: exact for k=4,5 ; Monte Carlo for k=6
rng = np.random.default_rng(7)
base = {}
for k in (4,5,6):
    if k in (4,5):
        cs = np.array([comps(np.isin(np.arange(N), c)) for c in combinations(range(N), k)])
    else:
        cs = np.array([comps(np.isin(np.arange(N), rng.integers(0,N,size=k))) for _ in range(400000)])
    base[k] = ((cs<=2).mean(), (cs>=3).mean(), cs.mean())
    print("random k=%d: P(<=2)=%.4f P(>=3)=%.4f mean comps=%.3f  (n=%d)" % (k, base[k][0], base[k][1], base[k][2], len(cs)))

# pooled expected rate over the 50 observed seeds, conditioned on each seed's k
ks = np.array([r[2] for r in rec])
exp_p = np.mean([base[k][0] for k in ks])
print("expected P(<=2 comps) under random placement for these seeds: %.4f" % exp_p)
# exact binomial tail: P(X >= 43 | n=50, p=exp_p)  (also for the 20-seed case)
def tail_ge(n, k, p):
    return sum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(k, n+1))
obs20 = 17
print("20 seeds: observed <=2 = 17/20 = %.2f ; binomial p-value (>=17 of 20) = %.3e" % (obs20/20, tail_ge(20, 17, exp_p)))
print("50 seeds: observed <=2 = %d/50 ; binomial p-value = %.3e" % (le2, tail_ge(50, le2, exp_p)))
# the hypothesis' claimed baseline 25-30%: how likely is 17/20 under it?
print("under claimed p=0.275: P(<=2 comps) would be 27.5%%; observed 85%% -> binomial p=%.3e" % tail_ge(20,17,0.275))
print("seeds with >=3 comps (4n):", [r[0] for r in rec if r[3]>=3], " with 8n:", [r[0] for r in rec if r[4]>=3])
print("seed 42: ", [r for r in rec if r[0]==42] or "not in 0-49")
W42,_ = som_lab.train_som(Xz, seed=42); u = np.unique(som_lab.node_species(Xz,W42,y)); m=np.ones(N,bool); m[u]=False
print("seed 42 unused:", np.flatnonzero(m).tolist(), "comps 4n", comps(m), "8n", comps(m, False))
