import numpy as np, movement_lab as ml
X,y,child = ml.load("spectr")
seeds = range(10)
per_seed=[]
for seed in seeds:
    hits_all=[]; crawl_hit=[]; crawl_n=0; tot_hit=0; tot_n=0
    for te in ml.folds(child, seed, k=9):
        tr = np.setdiff1d(np.arange(len(y)), te)
        Ztr,Zte = ml.standardize(X[tr], X[te])
        gtr,gte = ml.robust_map(Ztr, Zte, seed)
        h = ml.hits(gtr,gte, y[tr], y[te])
        hits_all.append(h)
        mask = y[te]==2
        crawl_hit.append(h[mask]); crawl_n += int(mask.sum())
        tot_hit += int(h.sum()); tot_n += len(h)
    h=np.concatenate(hits_all); ch=np.concatenate(crawl_hit)
    per_seed.append((seed, float(ch.mean()), int(ch.sum()), crawl_n, float(h.mean())))
    print(seed, f"crawl={ch.mean():.4f} ({int(ch.sum())}/{crawl_n})", f"overall={h.mean():.4f}")
all_c = np.concatenate([np.array([p[1]*p[3] for p in per_seed])]) # not needed
# pooled: sum hits / sum n (each seed same crawl_n=108? check)
print("pooled crawl", sum(p[2] for p in per_seed), "/", sum(p[3] for p in per_seed), "=", sum(p[2] for p in per_seed)/sum(p[3] for p in per_seed))
print("mean per-seed crawl", np.mean([p[1] for p in per_seed]), "min", min(p[1] for p in per_seed), "seeds>0.95:", sum(p[1]>0.95 for p in per_seed), "/10")
