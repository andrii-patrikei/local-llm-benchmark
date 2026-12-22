import numpy as np, time, som_lab
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5; K = rows*cols
D = np.sqrt(((Xz[:,None,:]-Xz[None,:,:])**2).sum(-1)); np.fill_diagonal(D, np.inf)
d3 = np.sort(D, axis=1)[:,2]
def grid_n(k):
    r,c = divmod(k, cols); o=[]
    if r>0: o.append(k-cols)
    if r<rows-1: o.append(k+cols)
    if c>0: o.append(k-1)
    if c<cols-1: o.append(k+1)
    return o
def fit(x, yv):
    x=np.asarray(x,float); yv=np.asarray(yv,float)
    dx=x-x.mean(); dy=yv-yv.mean()
    return (dx*dy).sum()/(dx*dx).sum(), (dx*dy).sum()/np.sqrt((dx*dx).sum()*(dy*dy).sum())
def measures(W):
    WD=np.sqrt(((W[:,None,:]-W[None,:,:])**2).sum(-1)); np.fill_diagonal(WD,np.inf)
    s=np.sort(WD,axis=1); m={}
    m['grid']=np.array([np.mean([np.linalg.norm(W[k]-W[j]) for j in grid_n(k)]) for k in range(K)])
    m['min']=s[:,0]; m['k3']=s[:,:3].mean(1); m['k5']=s[:,:5].mean(1)
    # density-style: count of other weights within radius r
    for r in (0.4,0.8):
        m['cnt%.1f'%r]=(WD<r).sum(1).astype(float)
    return m
keys=['grid','min','k3','k5','cnt0.4','cnt0.8']
acc={k:[] for k in keys}; t0=time.time()
maps=[som_lab.train_som(Xz, seed=s)[0] for s in range(40)]
for s,W in enumerate(maps):
    nd=som_lab.node_species(Xz,W,y); cnt=np.bincount(nd,minlength=K).astype(float)
    md3=np.bincount(nd,weights=d3,minlength=K)/np.maximum(cnt,1); occ=cnt>0
    m=measures(W); lg=np.log(md3[occ])
    for k in keys:
        v=m[k][occ]
        if k.startswith('cnt'):
            b,r=fit(lg, np.log(np.maximum(v,0.5)))  # +0.5 so zero-count nodes are usable
        else:
            b,r=fit(lg, np.log(v))
        acc[k].append((b,r))
print("40 seeds, node-level log(node density) vs log(mean d3 of node samples):")
for k in keys:
    a=np.array(acc[k])
    print("%-8s med_slope %+.3f  mean %+.3f  range %+.3f..%+.3f | mean_r %+.3f  #r>0.5 %d/40  #slope in[0.5,0.8] %d/40" %
          (k, np.median(a[:,0]), a[:,0].mean(), a[:,0].min(), a[:,0].max(), a[:,1].mean(), (a[:,1]>0.5).sum(), ((a[:,0]>=0.5)&(a[:,0]<=0.8)).sum()))
# permutation null: does the sample/node pairing carry real signal? (seed 0 map)
rng=np.random.default_rng(1234)
W=maps[0]; nd=som_lab.node_species(Xz,W,y); cnt=np.bincount(nd,minlength=K).astype(float)
md3=np.bincount(nd,weights=d3,minlength=K)/np.maximum(cnt,1); occ=cnt>0
m=measures(W)
for k in ('grid','min','k3'):
    obs=fit(np.log(md3[occ]), np.log(m[k][occ]))
    sl=[]; rr=[]
    for _ in range(500):
        perm=rng.permutation(occ.sum())
        b,r=fit(np.log(md3[occ]), np.log(m[k][occ][perm]))
        sl.append(b); rr.append(r)
    print("null %-5s obs slope %+.3f r %+.3f | null slope p5..p95 %+.3f..%+.3f | null r p95 %+.3f" %
          (k, obs[0], obs[1], np.percentile(sl,5), np.percentile(sl,95), np.percentile(rr,95)))
print("time %.1fs" % (time.time()-t0))