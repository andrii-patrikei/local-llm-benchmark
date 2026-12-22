import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5
# chance baseline: boundary nodes = perimeter = 2*8+2*5-4 = 26 of 40
print("chance fraction 26/40 =", 26/40)

def hull2d(pts):
    pts = sorted(set(map(tuple, pts)))
    if len(pts) < 3: return pts
    def half(P):
        H=[]
        for p in P:
            while len(H)>=2 and np.cross(H[-1]-H[-2], p-H[-1]) <= 0: H.pop()
            H.append(p)
        return H
    lo = half(pts); up = half(pts[::-1])
    return lo[:-1] + up[:-1]

def in_hull(p, H):
    n=len(H)
    for i in range(n):
        a=H[i]; b=H[(i+1)%n]
        if np.cross(b-a, p-a) < -1e-9: return False
    return True

seeds = range(15)
recs=[]
for s in seeds:
    W, info = som_lab.train_som(Xz, rows=rows, cols=cols, seed=s)
    d2 = som_lab.distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    used = np.unique(assign); unused = np.setdiff1d(np.arange(40), used)
    r = unused//cols; c = unused%cols
    bnd = ((r==0)|(r==rows-1)|(c==0)|(c==cols-1))
    centroid = W.mean(axis=0)
    du = np.linalg.norm(W[unused]-centroid, axis=1) if len(unused) else np.array([0.0])
    dd = np.linalg.norm(W[used]-centroid, axis=1)
    # convex hull in PC1-PC2 projection of weights
    mu = W.mean(axis=0); sd = W.std(axis=0)
    P = ((W-mu)/sd)
    _,_,vt = np.linalg.svd(P, full_matrices=False)
    proj = P @ vt[:2].T
    H = hull2d(proj[used])
    outside = int(sum(1 for k in unused if not in_hull(proj[k], H))) if len(unused) else 0
    # nearest-sample species composition of unused nodes
    near = assign  # nearest node per sample; instead use sample-> nearest node species
    comp=[]
    for k in unused:
        d = np.sqrt(d2[:,k])
        # samples whose nearest node is this unused node: none by definition; use 3 nearest samples
        idx = np.argsort(d)[:5]
        comp.append(",".join(np.unique(y[idx])))
    recs.append(dict(seed=s, n_un=len(unused), bnd=int(bnd.sum()), bf=bnd.mean() if len(unused) else np.nan,
                     ratio=du.mean()/dd.mean(), out=outside, n_out=len(unused),
                     pos=[(int(a),int(b)) for a,b in zip(r,c)],
                     te=som_lab.topographic_error(d2,cols), qe=som_lab.quantisation_error(d2),
                     comp=comp))
for r_ in recs:
    print(r_['seed'], "n_un=%d"%r_['n_un'], "bnd=%d"%r_['bnd'], "bf=%.2f"%r_['bf'],
          "ratio=%.2f"%r_['ratio'], "outside=%d/%d"%(r_['out'],r_['n_out']), r_['pos'])
bfs=np.array([r_['bf'] for r_ in recs]); rat=np.array([r_['ratio'] for r_ in recs])
print("mean boundary fraction %.3f  min %.2f max %.2f"%(bfs.mean(), bfs.min(), bfs.max()))
print("mean distance ratio %.3f  min %.2f max %.2f"%(rat.mean(), rat.min(), rat.max()))
print("seeds with bf>=0.8: %d/15 ; ratio>=1.2: %d/15"%((bfs>=0.8).sum(),(rat>=1.2).sum()))
print("total unused on boundary %d of %d"% (sum(r_['bnd'] for r_ in recs), sum(r_['n_un'] for r_ in recs)))
print("total outside hull %d"% sum(r_['out'] for r_ in recs))
