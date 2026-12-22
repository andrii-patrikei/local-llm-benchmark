import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()

def train_snapshot(Xz, rows=8, cols=5, steps=10000, alpha=(0.5,0.01), sigma=(3.0,0.5), seed=42, snap_at=500):
    n=len(Xz)
    rng=np.random.default_rng(seed)
    init_rows=rng.integers(0,n,size=rows*cols)
    sample_idx=rng.integers(0,n,size=steps)
    W0=Xz[init_rows].astype(float)
    W=W0.copy()
    r=np.repeat(np.arange(rows),cols).astype(float)
    c=np.tile(np.arange(cols),rows).astype(float)
    qe_trace=[]; snap=None
    for t in range(steps):
        a,s=som_lab.schedule(t,steps,alpha,sigma)
        x=Xz[sample_idx[t]]
        d2=((W-x)**2).sum(axis=1)
        bmu=int(np.argmin(d2))
        dr=r-bmu//cols; dc=c-bmu%cols
        h=np.exp(-(dr**2+dc**2)/(2.0*s**2))
        W+=a*h[:,None]*(x-W)
        if (t+1)%500==0:
            qe_trace.append((t+1, som_lab.quantisation_error(som_lab.distances(Xz,W))))
        if t+1==snap_at:
            snap=W.copy()
    return W, snap, qe_trace

# verify identical to som_lab on seed 42
W_lab, info = som_lab.train_som(Xz, seed=42, record_every=500)
W_my, snap, qt = train_snapshot(Xz, seed=42)
print("weights identical:", np.array_equal(W_lab, W_my))
print("qe_trace identical:", qt == info["qe_trace"])
print("qe@500 trace:", qt[0][1], " final:", qt[-1][1])
ev5 = som_lab.evaluate(Xz, snap, y, 8, 5)
evF = som_lab.evaluate(Xz, W_my, y, 8, 5)
print("seed42 step500:", {k: round(v,4) if isinstance(v,float) else v for k,v in ev5.items()})
print("seed42 final:  ", {k: round(v,4) if isinstance(v,float) else v for k,v in evF.items()})