import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5

def inside_hull_4d(p, S, iters=20000):
    n=S.shape[0]; lam=np.full(n,1.0/n); L=(np.linalg.norm(S,axis=1).max())**2; step=1.0/L
    for _ in range(iters):
        g=-2.0*S@(S.T@lam-p); lam=np.maximum(lam-step*g,0.0); lam/=lam.sum()
    return float(np.linalg.norm(S.T@lam-p))

W,_ = som_lab.train_som(Xz, rows=rows, cols=cols, seed=0)
d2=som_lab.distances(Xz,W); assign=np.argmin(d2,axis=1)
used=np.unique(assign); unused=np.setdiff1d(np.arange(40),used)
Su=W[used]
res_used=[inside_hull_4d(W[k],Su) for k in used[:10]]
print("used nodes' own residual (should be 0 if method works):", np.round(res_used,5))
res_un=[inside_hull_4d(W[k],Su) for k in unused]
print("unused residuals:", np.round(res_un,5))
# nearest used-node distance for unused vs used
dn_un=[np.linalg.norm(W[k]-Su,axis=1).min() for k in unused]
dn_used=[np.linalg.norm(W[k]-Su,axis=1).min() for k in used if k!=used[0]]
print("mean dist to nearest used node: unused %.3f used %.3f"%(np.mean(dn_un),np.mean(dn_used)))
# species composition of samples owned by boundary vs interior used nodes
bmask=np.zeros(40,bool)
for k in used:
    r,c=divmod(int(k),cols)
    bmask[k]=(r==0 or r==rows-1 or c==0 or c==cols-1)
for lab,sel in [("boundary-used",bmask&np.isin(np.arange(40),used)),("interior-used",~bmask&np.isin(np.arange(40),used))]:
    nodes=np.where(sel)[0]
    comp=[]
    for k in nodes:
        m=assign==k
        comp.append("/".join(f"{s}:{int((y[m]==s).sum())}" for s in ['setosa','versicolor','virginica']))
    print(lab, len(nodes), comp)
# virginica-direction check: is unused weight further from virginica samples than used?
cen={sp:Xz[y==sp].mean(axis=0) for sp in ['setosa','versicolor','virginica']}
for sp in cen:
    du=np.linalg.norm(W[unused]-cen[sp],axis=1).mean(); dd=np.linalg.norm(W[used]-cen[sp],axis=1).mean()
    print("dist to %s centroid: unused %.3f used %.3f ratio %.2f"%(sp,du,dd,du/dd))
