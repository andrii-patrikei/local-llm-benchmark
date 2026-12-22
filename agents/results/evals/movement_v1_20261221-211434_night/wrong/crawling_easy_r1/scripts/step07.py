import numpy as np, movement_lab as ml
seeds = tuple(range(6,16))
X,y,ch = ml.load("spectr"); n=len(y); crawl=y==2
per_seed=[]; flat=[]
for seed in seeds:
    folds=ml.folds(ch,seed); tot=0; nn=0; pf=[]
    for te in folds:
        tr=np.setdiff1d(np.arange(n),te)
        gtr,gte=ml.robust_map(*ml.standardize(X[tr],X[te]),seed)
        ci=np.where(crawl[te])[0]
        h=ml.hits(gtr,gte[ci],y[tr],y[te[ci]]); pf.append(h.mean()); tot+=int(h.sum()); nn+=len(ci)
    per_seed.append(tot/nn); flat+=pf
    print(f"seed {seed}: pooled {tot/nn:.4f} ({tot}/{nn}) folds<1: {sum(v<1 for v in pf)} min {min(pf):.3f}")
ps=np.array(per_seed)
print("seeds",len(ps),"mean",round(ps.mean(),4),"sd",round(ps.std(ddof=1),4),"min",round(ps.min(),4),">0.95:",int((ps>0.95).sum()),"/",len(ps))
print("per-fold mean over 10 seeds:",round(np.mean(flat),4),"folds>0.95:",sum(v>0.95 for v in flat),"/",len(flat))