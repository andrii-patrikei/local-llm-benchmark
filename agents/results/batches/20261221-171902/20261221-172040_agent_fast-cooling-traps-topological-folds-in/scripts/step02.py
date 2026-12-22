import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
mu = Xz.mean(0); U,S,Vt = np.linalg.svd(Xz-mu, full_matrices=False)
P2 = Vt[:2]  # (2,4)

def plaquettes(W, rows=8, cols=5):
    proj = (W @ P2.T)  # (40,2)
    signs = []
    for r in range(rows-1):
        for c in range(cols-1):
            k0=r*cols+c; k1=k0+1; k2=k0+cols+1; k3=k0+cols
            a,b,cc,d = proj[k0],proj[k1],proj[k2],proj[k3]
            area = 0.5*((a[0]*b[1]-b[0]*a[1])+(b[0]*cc[1]-cc[0]*b[1])+
                        (cc[0]*d[1]-d[0]*cc[1])+(d[0]*a[1]-a[0]*d[1]))
            signs.append(area)
    return np.array(signs)

for sig in [(3.0,0.5),(3.0,0.25)]:
    W,_ = som_lab.train_som(Xz, sigma=sig, seed=42)
    a = plaquettes(W)
    print("sigma",sig,"neg count",(a<0).sum(),"pos",(a>0).sum(),"min",round(a.min(),3),"max",round(a.max(),3))
    print("  areas sorted:", np.round(np.sort(a),3))