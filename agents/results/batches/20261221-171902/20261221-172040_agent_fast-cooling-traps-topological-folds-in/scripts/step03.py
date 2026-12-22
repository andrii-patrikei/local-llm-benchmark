import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
mu = Xz.mean(0); U,S,Vt = np.linalg.svd(Xz-mu, full_matrices=False)
P2 = Vt[:2]

def plaquette_areas(W, rows=8, cols=5):
    proj = W @ P2.T
    areas=[]
    for r in range(rows-1):
        for c in range(cols-1):
            k0=r*cols+c; k1=k0+1; k2=k0+cols+1; k3=k0+cols
            a,b,cc,d = proj[k0],proj[k1],proj[k2],proj[k3]
            areas.append(0.5*((a[0]*b[1]-b[0]*a[1])+(b[0]*cc[1]-cc[0]*b[1])+
                              (cc[0]*d[1]-d[0]*cc[1])+(d[0]*a[1]-a[0]*d[1])))
    return np.array(areas)

res={}
for sig,label in [((3.0,0.5),'slow'),((3.0,0.25),'fast')]:
    rows=[]
    for s in range(20):
        W,_ = som_lab.train_som(Xz, sigma=sig, seed=s)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        a = plaquette_areas(W)
        neg = int((a<0).sum())
        flips = min(neg, 28-neg)  # minority sign relative to dominant orientation
        rows.append((s, ev['qe'], ev['te'], neg, flips))
    res[label]=rows
    negs=np.array([r[3] for r in rows]); fl=np.array([r[4] for r in rows])
    print(label, "median neg:",np.median(negs),"median flips:",np.median(fl),
          "maps with neg>=1:",(negs>=1).sum(),"/20","maps with flips>=1:",(fl>=1).sum(),"/20")
    print("  per-seed (seed,qe,te,neg,flips):", rows)
np.save('tmp/res.npy', np.array([res['slow'],res['fast']],dtype=object), allow_pickle=True)