import numpy as np, movement_lab as ml
seeds = (1,2,3,4,5,42)
X,y,ch = ml.load("spectr"); n = len(y); crawl = y==2
per_seed = []
flat = []
for seed in seeds:
    folds = ml.folds(ch, seed); tot_hit=tot_n=0; all_hit=0; pf=[]
    for te in folds:
        tr = np.setdiff1d(np.arange(n), te); cm = crawl[te]
        gtr, gte = ml.robust_map(*ml.standardize(X[tr], X[te]), seed)
        h = ml.hits(gtr, gte[te[cm]], y[tr], y[te[cm]])
        pf.append(h.mean()); tot_hit += h.sum(); tot_n += h.sum()
        all_hit += ml.hits(gtr, gte[te], y[tr], y[te]).sum()
    per_seed.append(tot_hit/tot_n); flat += pf
    print(f"seed {seed}: crawl/fold " + " ".join(f"{v:.3f}" for v in pf) +
          f" | pooled {tot_hit/tot_n:.4f} ({tot_hit}/{tot_n}) | all-task {all_hit/n:.4f}")
print("folds:",len(flat),">0.95:",sum(v>0.95 for v in flat),"min",round(min(flat),4),"max",round(max(flat),4),"mean",round(np.mean(flat),4))
ps=np.array(per_seed); print("pooled crawl per seed:",np.round(ps,4),"mean",round(ps.mean(),4),"all>0.95:",bool((ps>0.95).all()),"n>0.95:",int((ps>0.95).sum()),"/",len(ps))
print("folds with misses (values <1):", sorted(v for v in flat if v<1.0))