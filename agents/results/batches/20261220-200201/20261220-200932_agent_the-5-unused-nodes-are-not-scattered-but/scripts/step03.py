import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5

def hull2d(pts):
    P = np.array(sorted(set(map(tuple, np.asarray(pts, float)))))
    if len(P) < 3: return P
    def half(Q):
        H=[]
        for p in Q:
            while len(H)>=2:
                v1 = H[-1]-H[-2]; v2 = p-H[-1]
                if v1[0]*v2[1]-v1[1]*v2[0] <= 0: H.pop()
                else: break
            H.append(p)
        return H
    lo = half(P); up = half(P[::-1])
    return np.array(lo[:-1] + up[:-1])

def in_hull(p, H):
    for i in range(len(H)):
        a=H[i]; b=H[(i+1)%len(H)]
        if (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0]) < -1e-9: return False
    return True

# sanity check on hand-made example: hull of (0,0),(2,0),(0,2); point (1,1) inside, (2,2) outside
H=hull2d([(0,0),(2,0),(0,2)])
print("hull check: inside", in_hull(np.array([1.,1.]),H), "outside", in_hull(np.array([2.,2.]),H))

recs=[]
for s in range(15):
    W, info = som_lab.train_som(Xz, rows=rows, cols=cols, seed=s)
    d2 = som_lab.distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    used = np.unique(assign); unused = np.setdiff1d(np.arange(40), used)
    r = unused//cols; c = unused%cols
    bnd = ((r==0)|(r==rows-1)|(c==0)|(c==cols-1))
    centroid = W.mean(axis=0)
    du = np.linalg.norm(W[unused]-centroid, axis=1)
    dd = np.linalg.norm(W[used]-centroid, axis=1)
    P = (W-W.mean(axis=0))/W.std(axis=0)
    _,_,vt = np.linalg.svd(P, full_matrices=False)
    proj = P @ vt[:2].T
    Hh = hull2d(proj[used])
    out = int(sum(1 for k in unused if not in_hull(proj[k], Hh)))
    # species of samples whose nearest node is unused-node? impossible; instead: distance of unused node to each species centroid
    cent = {sp: Xz[y==sp].mean(axis=0) for sp in ['setosa','versicolor','virginica']}
    dvec = {sp: np.linalg.norm(W[unused]-cent[sp], axis=1) for sp in cent}
    nearest_sp = [min(cent, key=lambda sp: dvec[sp][i]) for i in range(len(unused))]
    recs.append(dict(seed=s, n=len(unused), b=int(bnd.sum()), bf=bnd.mean(),
                     ratio=du.mean()/dd.mean(), out=out,
                     pos=[(int(a),int(b_)) for a,b_ in zip(r,c)], sp=nearest_sp))
for x in recs:
    print("seed %2d n_un=%d bnd=%d bf=%.2f ratio=%.2f outside=%d pos=%s sp=%s"%(
        x['seed'],x['n'],x['b'],x['bf'],x['ratio'],x['out'],x['pos'],x['sp']))
bf=np.array([x['bf'] for x in recs]); rt=np.array([x['ratio'] for x in recs])
print("mean bf %.3f (min %.2f max %.2f); seeds bf>=0.80: %d/15"%(bf.mean(),bf.min(),bf.max(),(bf>=0.8).sum()))
print("mean ratio %.3f (min %.2f max %.2f); seeds ratio>=1.2: %d/15"%(rt.mean(),rt.min(),rt.max(),(rt>=1.2).sum()))
print("pooled boundary %d of %d unused nodes"%(sum(x['b'] for x in recs), sum(x['n'] for x in recs)))
print("pooled outside hull %d of %d"%(sum(x['out'] for x in recs), sum(x['n'] for x in recs)))
from collections import Counter
print("nearest species of unused nodes:", Counter([s for x in recs for s in x['sp']]))
