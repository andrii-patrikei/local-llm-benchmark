import numpy as np, collections, movement_lab as ml
seeds = tuple(range(1,16)) + (42,)
X,y,ch = ml.load("spectr"); n=len(y); crawl=y==2
flat=[]; allacc=[]
for seed in seeds:
    tot=0; nn=0; ah=0
    for te in ml.folds(ch,seed):
        tr=np.setdiff1d(np.arange(n),te)
        gtr,gte=ml.robust_map(*ml.standardize(X[tr],X[te]),seed)
        ci=np.where(crawl[te])[0]
        h=ml.hits(gtr,gte[ci],y[tr],y[te[ci]]); flat.append(round(float(h.mean()),4)); tot+=int(h.sum()); nn+=len(ci)
        ah+=int(ml.hits(gtr,gte,y[tr],y[te]).sum())
    allacc.append(ah/n)
c=collections.Counter(flat)
print("folds:",len(flat),"counts:",dict(sorted(c.items())))
print("sub-0.95 folds:",sum(v for k,v in c.items() if k<=0.95),"== sum of:",
      {k:v for k,v in sorted(c.items()) if k<=0.95})
print(">0.95:",sum(v for k,v in c.items() if k>0.95))
print("all-task acc for seeds",list(seeds),":",np.round(np.array(allacc),4))
print("baseline mean check vs 0.79-0.83:", ml.score(ml.robust_map, seeds=(1,))["mean"])