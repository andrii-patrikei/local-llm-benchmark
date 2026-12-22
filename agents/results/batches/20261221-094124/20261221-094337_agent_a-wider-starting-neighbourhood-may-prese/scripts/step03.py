import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
ns = np.array([s != "setosa" for s in y])
def vvs(d2, y):   # third reading: mean per-node purity among nodes used by non-setosa
    assign = np.argmin(d2, axis=1)
    tot = cor = 0
    for node in np.unique(assign[ns]):
        yy = y[assign == node]
        _, c = np.unique(yy, return_counts=True)
        n = len(yy); cor += c.max()
        if ns[assign == node].any(): tot += n
    return cor / tot
res = {}
for sig in [(3.0,0.5),(5.0,0.5)]:
    out=[]
    for s in range(20,40):
        W,_ = som_lab.train_som(Xz, sigma=sig, seed=s)
        d2 = som_lab.distances(Xz,W)
        ev = som_lab.evaluate(Xz,W,y,8,5)
        out.append((ev['te'], ev['qe'], vvs(d2,y)))
    res[sig]=np.array(out)
    print(f"sigma={sig} seeds20-39: meanTE={res[sig][:,0].mean():.4f} meanQE={res[sig][:,1].mean():.4f} meanVVnodes={res[sig][:,2].mean():.4f}")
d_te = res[(5.,0.5)][:,0]-res[(3.,0.5)][:,0]
d_vv = res[(5.,0.5)][:,2]-res[(3.,0.5)][:,2]
print("dTE mean %.4f sd %.4f | dVVnodes mean %.4f sd %.4f n<=-0.02: %d" % (d_te.mean(), d_te.std(ddof=1), d_vv.mean(), d_vv.std(ddof=1), (d_vv<=-0.02).sum()))