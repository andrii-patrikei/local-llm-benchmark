import numpy as np, movement_lab as ml
sets = ("spectr",)
seeds = (1,2,3,4,5,42)
X,y,ch = ml.load("spectr")
n = len(y); crawl = y==2
res = {}
for seed in seeds:
    folds = ml.folds(ch, seed)
    per_fold, tot_hit, tot_n = [], 0, 0
    all_hit = 0
    for te in folds:
        tr = np.setdiff1d(np.arange(n), te)
        gtr, gte = ml.robust_map(*ml.standardize(X[tr], X[te]), seed)
        h = ml.hits(gtr, gte[te[crawl]], y[tr], y[te[crawl]])   # crawling rows only, names from full training part
        per_fold.append(h.mean()); tot_hit += h.sum(); tot_n += len(h)
        h_all = ml.hits(gtr, gte[te], y[tr], y[te])
        all_hit += h_all.sum()
    res[seed] = (per_fold, tot_hit/tot_n, all_hit/n)
    print(f"seed {seed}: crawl/fold " + " ".join(f"{v:.3f}" for v in per_fold) +
          f" | pooled {tot_hit/tot_n:.4f} ({tot_hit}/{tot_n}) | all-task acc {all_hit/n:.4f}")
flat = [v for s in seeds for v in res[s][0]]
print("folds:", len(flat), ">0.95:", sum(v>0.95 for v in flat), "min", min(flat), "max", max(flat), "mean", np.mean(flat))
pooled = np.concatenate([[res[s][1]] for s in seeds]); allacc = np.concatenate([[res[s][2]] for s in seeds])
print("pooled crawl per seed:", np.round(pooled,4), "mean", pooled.mean(), "all>0.95:", (pooled>0.95).all())
print("spectr overall acc per seed:", np.round(allacc,4), "mean", allacc.mean())