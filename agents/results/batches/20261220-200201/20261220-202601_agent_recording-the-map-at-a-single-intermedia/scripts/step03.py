import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()

def train_snapshot(Xz, rows=8, cols=5, steps=10000, alpha=(0.5,0.01), sigma=(3.0,0.5), seed=42, snap_at=500):
    n=len(Xz)
    rng=np.random.default_rng(seed)
    init_rows=rng.integers(0,n,size=rows*cols)
    sample_idx=rng.integers(0,n,size=steps)
    W=Xz[init_rows].astype(float)
    r=np.repeat(np.arange(rows),cols).astype(float)
    c=np.tile(np.arange(cols),rows).astype(float)
    snap=None
    for t in range(steps):
        a,s=som_lab.schedule(t,steps,alpha,sigma)
        x=Xz[sample_idx[t]]
        d2=((W-x)**2).sum(axis=1)
        bmu=int(np.argmin(d2))
        dr=r-bmu//cols; dc=c-bmu%cols
        h=np.exp(-(dr**2+dc**2)/(2.0*s**2))
        W+=a*h[:,None]*(x-W)
        if t+1==snap_at: snap=W.copy()
    return W, snap

print("seed | purity500 purityFin d_pur | QE500 QEfin d_QE | TE500 TEfin")
cnt_pur=cnt_qe=0
for seed in range(10):
    Wf, s5 = train_snapshot(Xz, seed=seed)
    e5 = som_lab.evaluate(Xz, s5, y, 8, 5)
    ef = som_lab.evaluate(Xz, Wf, y, 8, 5)
    dp = e5["purity"]-ef["purity"]; dq = e5["qe"]-ef["qe"]
    if abs(dp)>=0.05: cnt_pur+=1
    if dq>=0.1: cnt_qe+=1
    print(f"{seed:4d} | {e5['purity']:.4f} {ef['purity']:.4f} {dp:+.4f} | {e5['qe']:.4f} {ef['qe']:.4f} {dq:+.4f} | {e5['te']:.4f} {ef['te']:.4f}")
print("seeds |dpurity|>=0.05:", cnt_pur, "/10 ; seeds dQE>=0.1:", cnt_qe, "/10")

# secondary reading: separate run with steps=500 (schedule compressed to 500)
print("\nsecondary reading (separate steps=500 runs, seeds 0-9):")
cnt_pur2=cnt_qe2=0
for seed in range(10):
    W5, _ = train_snapshot(Xz, steps=500, snap_at=500, seed=seed)
    Wf, _ = train_snapshot(Xz, seed=seed)
    e5 = som_lab.evaluate(Xz, W5, y, 8, 5)
    ef = som_lab.evaluate(Xz, Wf, y, 8, 5)
    dp=e5["purity"]-ef["purity"]; dq=e5["qe"]-ef["qe"]
    if abs(dp)>=0.05: cnt_pur2+=1
    if dq>=0.1: cnt_qe2+=1
    print(f"{seed:4d} | {e5['purity']:.4f} {ef['purity']:.4f} {dp:+.4f} | {e5['qe']:.4f} {ef['qe']:.4f} {dq:+.4f}")
print("alt reading: seeds |dpurity|>=0.05:", cnt_pur2, "/10 ; seeds dQE>=0.1:", cnt_qe2, "/10")