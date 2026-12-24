import numpy as np, movement_lab as ml
X,y,child = ml.load("spectr")
vals=[]
for seed in range(10,20):
    ch=[]; tot=0
    for te in ml.folds(child, seed, k=9):
        tr=np.setdiff1d(np.arange(len(y)), te)
        Ztr,Zte=ml.standardize(X[tr], X[te])
        gtr,gte=ml.robust_map(Ztr,Zte,seed)
        h=ml.hits(gtr,gte,y[tr],y[te])
        ch.append(h[y[te]==2]); tot+=int((y[te]==2).sum())
    c=np.concatenate(ch); vals.append(float(c.mean())); print(seed, f"{c.mean():.4f} ({int(c.sum())}/{tot})")
print("mean", np.mean(vals), "pooled", sum(v*108 for v in vals)/1080, "seeds>0.95", sum(v>0.95 for v in vals), "/10", "min", min(vals))
