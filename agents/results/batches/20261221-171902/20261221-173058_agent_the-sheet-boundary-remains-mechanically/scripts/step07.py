import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5
rr=np.repeat(np.arange(rows),cols); cc=np.tile(np.arange(cols),rows)
bm=(np.isin(rr,[0,1,6,7]))|(np.isin(cc,[0,1,3,4]))
def train_snapshot(Xz,rows,cols,steps=10000,alpha=(0.5,0.01),sigma=(3.0,0.5),seed=42,snaps=(9000,10000)):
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
for sig_end in (0.5,1.0):
    B=[];I=[];R=[]
    for sd in range(20):
        sn=train_snapshot(Xz,rows,cols,seed=sd,sigma=(3.0,sig_end))
        d=np.sqrt(((sn[10000]-sn[9000])**2).sum(axis=1))
        B.append(d[bm].mean()); I.append(d[~bm].mean()); R.append(d[bm].mean()/d[~bm].mean())
    B=np.array(B);I=np.array(I);R=np.array(R)
    print(f"sigma_end={sig_end}: boundary mean disp={B.mean():.5f} (sd {B.std():.5f}), interior={I.mean():.5f} (sd {I.std():.5f}), ratio mean={R.mean():.4f} sd={R.std():.4f}, ratio>=1.5 in {(R>=1.5).sum()}/20 seeds, ratio<1.2 in {(R<1.2).sum()}/20")
    print("   per-seed ratios:", np.round(R,3).tolist())