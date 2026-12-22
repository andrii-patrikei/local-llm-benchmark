import numpy as np, som_lab, time
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5
rr = np.repeat(np.arange(rows), cols); cc = np.tile(np.arange(cols), rows)

def train_snapshot(Xz, rows, cols, steps=10000, alpha=(0.5,0.01), sigma=(3.0,0.5), seed=42, snaps=(9000,10000)):
    n=len(Xz); rng=np.random.default_rng(seed)
    init_rows=rng.integers(0,n,size=rows*cols); sample_idx=rng.integers(0,n,size=steps)
    W=Xz[init_rows].astype(float).copy()
    r=np.repeat(np.arange(rows),cols).astype(float); c=np.tile(np.arange(cols),rows).astype(float)
    out={}
    for t in range(steps):
        a,s=som_lab.schedule(t,steps,alpha,sigma)
        x=Xz[sample_idx[t]]
        bmu=int(np.argmin(((W-x)**2).sum(axis=1)))
        h=np.exp(-(((r-bmu//cols)**2+(c-bmu%cols)**2))/(2.0*s**2))
        W+=a*h[:,None]*(x-W)
        if (t+1) in snaps: out[t+1]=W.copy()
    return out

# per-seed print for seeds 0-19 (main definition), plus alt definition (outer 1 ring) and seeds 20-39
def ratio(snaps, bmask):
    d = np.sqrt(((snaps[10000]-snaps[9000])**2).sum(axis=1))
    return d[bmask].mean()/d[~bmask].mean(), d[bmask].mean(), d[~bmask].mean()

for tag, seeds in (("0-19", range(20)), ("20-39", range(20,40))):
    for sig_end in (0.5,1.0):
        vals=[]
        for sd in seeds:
            sn=train_snapshot(Xz,rows,cols,seed=sd,sigma=(3.0,sig_end))
            bm = (np.isin(rr,[0,1,6,7])) | (np.isin(cc,[0,1,3,4]))
            r_,bd,it = ratio(sn,bm)
            # alt: outer one ring -> interior rows2-6? no: rows 1..6 and cols 1..3 = 18 nodes
            bm1 = (rr==0)|(rr==7)|(cc==0)|(cc==4)
            r1,_,_ = ratio(sn,bm1)
            vals.append((sd,r_,r1))
        v=np.array([x[1] for x in vals]); v1=np.array([x[2] for x in vals])
        print(f"{tag} sigma_end={sig_end}: main-def ratio mean={v.mean():.4f} med={np.median(v):.4f} range=[{v.min():.3f},{v.max():.3f}]; >=1.5:{(v>=1.5).sum()} >=1.2:{(v>=1.2).sum()}")
        print(f"          alt-def (1-ring boundary, 22/18 nodes): mean={v1.mean():.4f} med={np.median(v1):.4f}")