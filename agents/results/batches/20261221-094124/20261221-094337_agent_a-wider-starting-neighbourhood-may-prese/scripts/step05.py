import numpy as np, som_lab, inspect
sig = inspect.signature(som_lab.train_som)
print("train_som defaults:", {k: sig.parameters[k].default for k in ('rows','cols','steps','alpha','sigma','init')})
X, Xz, y = som_lab.load_iris()
ns = np.array([s != "setosa" for s in y])
idx = np.where(ns)[0]

def readings(d2, y, ns):
    assign = np.argmin(d2, axis=1).astype(int)
    # A: majority over ALL samples on the node, averaged over non-setosa samples
    lab = np.empty(40, dtype='<U12')
    for node in range(40):
        m = assign == node
        if m.any():
            _, c = np.unique(y[m], return_counts=True)
            lab[node] = y[m][np.argmax(c)]
    A = float((lab[assign[idx]] == y[idx]).mean())
    # B: majority over non-setosa samples only, averaged over non-setosa samples
    labB = np.empty(40, dtype='<U12')
    for node in range(40):
        m = (assign == node) & ns
        if m.any():
            _, c = np.unique(y[m], return_counts=True)
            labB[node] = y[m][np.argmax(c)]
    B = float((labB[assign[idx]] == y[idx]).mean())
    # C: unweighted mean of per-node purity fractions over nodes used by non-setosa
    used = np.unique(assign[idx])
    fr = []
    for node in used:
        yy = y[assign == node]; _, c = np.unique(yy, return_counts=True)
        fr.append(c.max() / len(yy))
    C = float(np.mean(fr))
    return A, B, C

for s0, label in [(0, "seeds0-19"), (20, "seeds20-39")]:
    acc = {}
    for sp in [(3.0, 0.5), (5.0, 0.5)]:
        R = []
        for s in range(s0, s0 + 20):
            W, info = som_lab.train_som(Xz, sigma=sp, seed=s)
            assert info['init'] == 'data'
            ev = som_lab.evaluate(Xz, W, y, 8, 5)
            R.append(list(readings(som_lab.distances(Xz, W), y, ns)) + [ev['te'], ev['qe']])
        acc[sp] = np.array(R)
    print(label, "init asserted 'data'; steps default =", sig.parameters['steps'].default)
    for name, sp in [("3.0", (3.0, 0.5)), ("5.0", (5.0, 0.5))]:
        a = acc[sp]
        print(f"  sigma start {name}: A={a[:,0].mean():.4f} B={a[:,1].mean():.4f} C={a[:,2].mean():.4f} TE={a[:,3].mean():.4f} QE={a[:,4].mean():.4f}")
    for j, nm in [(0,'A'),(1,'B'),(2,'C'),(3,'TE'),(4,'QE')]:
        d = acc[(5.0,0.5)][:,j] - acc[(3.0,0.5)][:,j]
        cnt = int((d <= -0.02).sum()) if nm in ('A','B','C') else '-'
        print(f"  d{nm}: mean {d.mean():+.4f} sd {d.std(ddof=1):.4f} min {d.min():+.4f} max {d.max():+.4f} n<=-0.02 {cnt}")