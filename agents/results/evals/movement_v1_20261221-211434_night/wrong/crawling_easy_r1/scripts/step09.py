import numpy as np, movement_lab as ml
seeds = tuple(range(1,16)) + (42,)
X,y,ch = ml.load("spectr"); n=len(y); crawl=y==2
per_seed=[]; flat=[]; grand_hit=0; grand_n=0; mism=0
for seed in seeds:
    folds=ml.folds(ch,seed); tot=nn=0; pf=[]
    for te in folds:
        tr=np.setdiff1d(np.arange(n),te)
        gtr,gte=ml.robust_map(*ml.standardize(X[tr],X[te]),seed)
        ci=np.where(crawl[te])[0]
        h=ml.hits(gtr,gte[ci],y[tr],y[te[ci]])
        # independent cross-check: name the training groups, then test crawling rows
        nm=ml.name_groups(gtr,ytr=ytr:=y[tr])
        ok=((nm[np.minimum(gte,7)]==2)&(y[te]==2)).sum()
        mism += int(ok!=int(h.sum()))
        pf.append(h.mean()); tot+=int(h.sum()); nn+=len(ci)
    per_seed.append(tot/nn); flat+=pf; grand_hit+=tot; grand_n+=nn
ps=np.array(per_seed)
print("seeds:",len(seeds),"pooled crawl recall",f"{grand_hit/grand_n:.4f}",f"({grand_hit}/{grand_n})")
print("per-seed:",np.round(ps,4))
print("mean",round(ps.mean(),4),"sd",round(ps.std(ddof=1),4),"min",round(ps.min(),4),"max",round(ps.max(),4),">0.95:",int((ps>0.95).sum()),"/",len(ps))
print("per-fold: n",len(flat),"mean",round(np.mean(flat),4),"min",round(min(flat),4),">0.95:",sum(v>0.95 for v in flat),"/",len(flat),"==1.0:",sum(v==1.0 for v in flat))
print("cross-check mismatches:",mism)