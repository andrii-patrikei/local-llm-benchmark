import numpy as np, time, som_lab
X, Xz, y = som_lab.load_iris()
n = Xz.shape[0]; rows, cols = 8, 5; K = rows*cols
D = np.sqrt(((Xz[:,None,:]-Xz[None,:,:])**2).sum(-1)); np.fill_diagonal(D, np.inf)
d3 = np.sort(D, axis=1)[:,2]
def nbrs(k):
    r,c = divmod(k, cols); o=[]
    if r>0: o.append(k-cols)
    if r<rows-1: o.append(k+cols)
    if c>0: o.append(k-1)
    if c<cols-1: o.append(k+1)
    return o
def fit(x, yv):
    x=np.asarray(x,float); yv=np.asarray(yv,float)
    dx=x-x.mean(); dy=yv-yv.mean()
    b=(dx*dy).sum()/(dx*dx).sum()
    r=(dx*dy).sum()/np.sqrt((dx*dx).sum()*(dy*dy).sum())
    return b, r
t0=time.time(); out=[]; pooled_g=[]; pooled_n=[]
for s in range(20):
    W, info = som_lab.train_som(Xz, seed=s)
    nodes = som_lab.node_species(Xz, W, y)
    ev = som_lab.evaluate(Xz, W, y, rows, cols)
    cnt = np.bincount(nodes, minlength=K).astype(float)
    md3 = np.bincount(nodes, weights=d3, minlength=K)/np.maximum(cnt,1)
    sp_g = np.array([np.mean([np.linalg.norm(W[k]-W[j]) for j in nbrs(k)]) for k in range(K)])
    WD = np.sqrt(((W[:,None,:]-W[None,:,:])**2).sum(-1)); np.fill_diagonal(WD, np.inf)
    sp_n = WD.min(axis=1)
    occ = cnt>0
    lg = np.log(md3[occ])
    bg, rg = fit(lg, np.log(sp_g[occ]))
    bn, rn = fit(lg, np.log(sp_n[occ]))
    bc, rc = fit(lg, np.log(cnt[occ]))
    pooled_g.append((lg, np.log(sp_g[occ]))); pooled_n.append((lg, np.log(sp_n[occ])))
    out.append((s, ev['qe'], ev['te'], int(occ.sum()), bg, rg, bn, rn, bc, rc))
print("seed   QE     TE   occ  slope_grid  r_grid  slope_near r_near  slope_cnt r_cnt")
for o in out:
    print("%3d %6.4f %6.4f %3d  %+7.3f %+6.3f  %+7.3f %+6.3f  %+7.3f %+6.3f" % o)
pg = np.concatenate([np.stack(a) for a in pooled_g], axis=1)
pn = np.concatenate([np.stack(a) for a in pooled_n], axis=1)
print("pooled grid slope/r: %.3f %.3f | pooled near: %.3f %.3f" % (fit(pg[0],pg[1])[0], fit(pg[0],pg[1])[1], fit(pn[0],pn[1])[0], fit(pn[0],pn[1])[1]))
arr = np.array([[o[4],o[5],o[6],o[7],o[8],o[9]] for o in out])
print("median slope_grid %.3f mean %.3f | #r_grid>0.5: %d/20 | #r_near>0.5: %d/20 | #slope_grid in[0.5,0.8]: %d" %
      (np.median(arr[:,0]), arr[:,0].mean(), (arr[:,1]>0.5).sum(), (arr[:,3]>0.5).sum(), ((arr[:,0]>=0.5)&(arr[:,0]<=0.8)).sum()))
print("median slope_near %.3f | median slope_cnt %.3f | #r_cnt>0.5: %d" % (np.median(arr[:,2]), np.median(arr[:,4]), (arr[:,5]>0.5).sum()))
print("mean QE %.4f mean TE %.4f occ range %d-%d | time %.1fs" % (np.mean([o[1] for o in out]), np.mean([o[2] for o in out]), min(o[3] for o in out), max(o[3] for o in out), time.time()-t0))