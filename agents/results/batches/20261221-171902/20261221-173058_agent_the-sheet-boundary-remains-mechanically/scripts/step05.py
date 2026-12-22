import numpy as np, som_lab, time
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5
rr = np.repeat(np.arange(rows), cols); cc = np.tile(np.arange(cols), rows)
boundary = (np.isin(rr, [0,1,6,7])) | (np.isin(cc, [0,1,3,4]))
interior = ~boundary
print("boundary nodes:", boundary.sum(), "interior:", interior.sum(), "interior idx:", np.where(interior)[0])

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

seeds=list(range(20))
res={}
t0=time.time()
for sig_end in (0.5,1.0):
    per=[]
    for sd in seeds:
        sn=train_snapshot(Xz,rows,cols,seed=sd,sigma=(3.0,sig_end))
        d=np.sqrt(((sn[10000]-sn[9000])**2).sum(axis=1))  # RMS over 4 features == L2 norm here
        rms=np.sqrt(((sn[10000]-sn[9000])**2).mean(axis=1))  # RMS per feature
        per.append((rms[boundary].mean()/rms[interior].mean(), d[boundary].mean()/d[interior].mean(),
                    np.median(rms[boundary])/np.median(rms[interior])))
        Wf=sn[10000]
        if sd==0:
            m=som_lab.evaluate(Xz,Wf,y,rows,cols); print("sigma_end",sig_end,"seed0 metrics",{k:round(v,4) if isinstance(v,float) else v for k,v in m.items()})
    res[sig_end]=np.array(per)
    a=res[sig_end]
    print(f"sigma_end={sig_end}: mean RMS-ratio(b/i)={a[:,0].mean():.4f} median={np.median(a[:,0]):.4f} min={a[:,0].min():.4f} max={a[:,0].max():.4f}")
    print(f"   L2-norm ratio mean={a[:,1].mean():.4f}; median-of-RMS ratio mean={a[:,2].mean():.4f}")
    thr = 1.5 if sig_end==1.0 else 1.2
    print(f"   seeds with ratio>= {thr}: {(a[:,0]>=thr).sum()}/20   (L2: {(a[:,1]>=thr).sum()}/20)")
print("time", round(time.time()-t0,1),"s")
np.save("tmp_res.npy", res)