import numpy as np, movement_lab as ml
seeds=(1,2,3)
out={}
for s in ml.SETS:
    X,y,ch=ml.load(s); n=len(y); crawl=y==2; vals=[]
    for seed in seeds:
        tot=nn=0
        for te in ml.folds(ch,seed):
            tr=np.setdiff1d(np.arange(n),te)
            gtr,gte=ml.robust_map(*ml.standardize(X[tr],X[te]),seed)
            ci=np.where(crawl[te])[0]
            h=ml.hits(gtr,gte[ci],y[tr],y[te[ci]]); tot+=int(h.sum()); nn+=len(ci)
        vals.append(tot/nn)
    out[s]=vals; print(s, np.round(vals,4), "mean", round(np.mean(vals),4))